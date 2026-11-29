import json
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

# === 策略參數（對應 Pine Script 設定）===
ATR_PERIOD = 14
FACTOR = 3.8
EMA_LENGTH = 20
CONFIRM_BARS = 2
STAGE_LEN = 150       # 日線 150D SMA
MAX_EXT_PCT = 20.0    # 最大乖離率 %
USE_VOL_FILTER = False
VOL_MULT = 1.2

# === SMC 訂單塊參數 ===
OB_IMP_MULT = 1.5     # 強勢上漲力度 (倍數 ATR)
REQUIRE_IDM = True    # 是否要求先掃破誘導低點 (IDM Sweep)
SL_BUFFER_ATR = 0.2   # 止損緩衝 (ATR 倍數)

FALLBACK_HK_STOCKS = {
    "0700.HK": "騰訊控股", "9988.HK": "阿里巴巴-W", "3690.HK": "美團-W",
    "1810.HK": "小米集團-W", "1211.HK": "比亞迪股份", "0941.HK": "中國移動",
    "0883.HK": "中國海洋石油", "0939.HK": "建設銀行", "0005.HK": "匯豐控股",
    "0388.HK": "香港交易所", "1299.HK": "友邦保險", "9618.HK": "京東集團-SW",
    "9999.HK": "網易-S", "2020.HK": "安踏體育", "0981.HK": "中芯國際",
    "2318.HK": "中國平安", "0386.HK": "中國石油化工", "1088.HK": "中國神華",
    "0992.HK": "聯想集團", "2269.HK": "藥明生物"
}


def get_hk_connect_stocks():
    """獲取全部港股通成分股列表"""
    try:
        import akshare as ak
        df = ak.stock_hk_ggt_components_em()
        stocks = {}
        for _, row in df.iterrows():
            code = str(row["代码"]).zfill(5)
            yf_code = f"{code[1:] if code.startswith('0') else code}.HK"
            stocks[yf_code] = str(row["名称"])
        if stocks:
            return stocks
    except Exception as e:
        print(f"無法從 AkShare 獲取港股通名單，改用備用名單: {e}")
    return FALLBACK_HK_STOCKS


def calc_supertrend_and_atr(df: pd.DataFrame, factor: float, atr_period: int):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / atr_period, adjust=False).mean()
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + factor * atr
    lower_basic = hl2 - factor * atr

    n = len(df)
    upper = np.zeros(n)
    lower = np.zeros(n)
    direction = np.ones(n)
    supertrend = np.zeros(n)

    for i in range(n):
        if i == 0:
            upper[i] = upper_basic.iloc[i]
            lower[i] = lower_basic.iloc[i]
            direction[i] = 1
            supertrend[i] = upper[i]
            continue

        upper[i] = (
            upper_basic.iloc[i]
            if (upper_basic.iloc[i] < upper[i - 1] or close.iloc[i - 1] > upper[i - 1])
            else upper[i - 1]
        )
        lower[i] = (
            lower_basic.iloc[i]
            if (lower_basic.iloc[i] > lower[i - 1] or close.iloc[i - 1] < lower[i - 1])
            else lower[i - 1]
        )

        if direction[i - 1] == 1:
            direction[i] = -1 if close.iloc[i] > upper[i] else 1
        else:
            direction[i] = 1 if close.iloc[i] < lower[i] else -1

        supertrend[i] = lower[i] if direction[i] == -1 else upper[i]

    return (
        pd.Series(supertrend, index=df.index),
        pd.Series(direction, index=df.index),
        atr,
    )


def analyze_stock(ticker: str, name: str):
    df = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=True)
    if df.empty or len(df) < STAGE_LEN + 10:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    supertrend, direction, atr = calc_supertrend_and_atr(df, FACTOR, ATR_PERIOD)
    ema20 = df["Close"].ewm(span=EMA_LENGTH, adjust=False).mean()
    vol_sma = df["Volume"].rolling(20).mean()
    stage_ma = df["Close"].rolling(STAGE_LEN).mean()

    is_up = direction < 0
    is_down = direction > 0
    ema_up = ema20 > ema20.shift(1)
    ema_down = ema20 < ema20.shift(1)
    stage_ma_rising = stage_ma >= stage_ma.shift(5)
    ext_pct = (df["Close"] - stage_ma) / stage_ma * 100
    vol_ok = True if not USE_VOL_FILTER else (df["Volume"] > vol_sma * VOL_MULT)

    is_stage2a = (df["Close"] > stage_ma) & stage_ma_rising & (ext_pct <= MAX_EXT_PCT)

    up_streak = is_up.groupby((~is_up).cumsum()).cumsum()
    down_streak = is_down.groupby((~is_down).cumsum()).cumsum()
    up_confirmed = up_streak >= CONFIRM_BARS
    down_confirmed = down_streak >= CONFIRM_BARS

    raw_buy = is_stage2a & up_confirmed & (df["Close"] > ema20) & ema_up & vol_ok
    raw_sell = (down_confirmed & (df["Close"] < ema20) & ema_down) | (
        (df["Close"] < stage_ma) & (df["Close"].shift(1) < stage_ma.shift(1))
    )

    # === 狀態機：同時追蹤 Stage 2A 與 SMC Order Block ===
    trend_state = 0
    last_signal = "HOLD"
    last_signal_date = ""

    ob_active = False
    ob_high = None
    ob_low = None
    ob_bar = -1
    swing_high = None
    idm_low = None
    idm_swept = False
    ob_tapped = False
    ob_triggered = False
    ob_buy_today = False
    ob_signal_date = ""

    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    a = atr.values
    sma_arr = stage_ma.values
    sma_rise_arr = stage_ma_rising.values

    n = len(df)
    for i in range(n):
        date_str = df.index[i].strftime("%Y-%m-%d")

        # 1. Stage 2A 狀態更新
        if raw_buy.iloc[i] and trend_state != 1:
            trend_state = 1
            last_signal = "BUY_2A"
            last_signal_date = date_str
        elif raw_sell.iloc[i] and trend_state == 1:
            trend_state = 0
            last_signal = "SELL"
            last_signal_date = date_str

        # 2. SMC Order Block 偵測 (從第 3 根 K 線開始)
        if i >= 2 and not np.isnan(sma_arr[i]) and not np.isnan(a[i]):
            is_impulse_up = (
                c[i - 2] < o[i - 2]
                and c[i - 1] > o[i - 1]
                and c[i] > o[i]
                and (c[i] - o[i - 1]) >= a[i] * OB_IMP_MULT
                and c[i] > h[i - 2]
            )
            if is_impulse_up and c[i] > sma_arr[i]:
                ob_active = True
                ob_high = float(h[i - 2])
                ob_low = float(l[i - 2])
                ob_bar = i - 2
                swing_high = float(max(h[i], h[i - 1]))
                idm_low = None
                idm_swept = False
                ob_tapped = False
                ob_triggered = False

        if ob_active:
            if h[i] > swing_high:
                swing_high = float(h[i])

            # 偵測 OB 上方的第一個小回調低點作為誘導 (IDM)
            if idm_low is None and i >= 2 and (i - 1) > ob_bar + 2:
                if l[i - 1] < l[i - 2] and l[i - 1] < l[i] and l[i - 1] > ob_high:
                    idm_low = float(l[i - 1])

            if idm_low is not None and l[i] < idm_low:
                idm_swept = True

            if l[i] <= ob_high and h[i] >= ob_low:
                ob_tapped = True

            # 作廢：收盤跌破 OB 下緣
            if c[i] < ob_low:
                ob_active = False
            else:
                sweep_ok = (not REQUIRE_IDM) or idm_swept
                trend_ok = (not np.isnan(sma_arr[i])) and (c[i] > sma_arr[i]) and bool(sma_rise_arr[i])
                if ob_tapped and sweep_ok and trend_ok and c[i] > o[i] and c[i] >= ob_low and not ob_triggered:
                    ob_triggered = True
                    ob_signal_date = date_str
                    if i == n - 1:
                        ob_buy_today = True

    latest_close = float(c[-1])
    prev_close = float(c[-2])
    chg_pct = (latest_close - prev_close) / prev_close * 100
    today_str = df.index[-1].strftime("%Y-%m-%d")

    # 綜合訊號判定
    if ob_buy_today:
        status = "BUY_OB"
    elif last_signal_date == today_str:
        status = last_signal
    elif ob_active and ob_tapped and (not ob_triggered):
        status = "IN_OB"
    elif trend_state == 1:
        status = "HOLD_LONG"
    else:
        status = "WATCH"

    # 計算 SMC 止損、前高止盈與盈虧比 (R:R)
    sl_price = round(ob_low - float(a[-1]) * SL_BUFFER_ATR, 2) if ob_active and ob_low else None
    tp_price = round(swing_high, 2) if ob_active and swing_high else None
    rr_ratio = None
    if sl_price and tp_price and latest_close > sl_price and tp_price > latest_close:
        rr_ratio = round((tp_price - latest_close) / (latest_close - sl_price), 2)

    return {
        "ticker": ticker,
        "name": name,
        "close": round(latest_close, 2),
        "chg_pct": round(chg_pct, 2),
        "stage_ma": round(float(sma_arr[-1]), 2),
        "ema20": round(float(ema20.iloc[-1]), 2),
        "supertrend": round(float(supertrend.iloc[-1]), 2),
        "ext_pct": round(float(ext_pct.iloc[-1]), 2),
        "is_stage2a": bool(is_stage2a.iloc[-1]),
        "trend_state": trend_state,
        "status": status,
        "last_signal_date": ob_signal_date if status == "BUY_OB" else last_signal_date,
        # SMC Order Block 資訊
        "ob_active": ob_active,
        "ob_low": round(ob_low, 2) if ob_active and ob_low else None,
        "ob_high": round(ob_high, 2) if ob_active and ob_high else None,
        "idm_low": round(idm_low, 2) if ob_active and idm_low else None,
        "idm_swept": bool(idm_swept) if ob_active else False,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "rr_ratio": rr_ratio,
    }


def main():
    stocks = get_hk_connect_stocks()
    results = []

    for ticker, name in stocks.items():
        try:
            res = analyze_stock(ticker, name)
            if res:
                results.append(res)
        except Exception as e:
            print(f"跳過 {ticker}: {e}")

    # 排序：今日 Buy OB > 今日 Buy 2A > 回踩 OB 等待陽線 > 賣出 > 持倉中 > 觀望
    priority = {"BUY_OB": 0, "BUY_2A": 1, "IN_OB": 2, "SELL": 3, "HOLD_LONG": 4, "WATCH": 5}
    results.sort(key=lambda x: (priority.get(x["status"], 9), -int(x["idm_swept"]), -int(x["is_stage2a"]), x["ext_pct"]))

    hkt = timezone(timedelta(hours=8))
    output = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "total_scanned": len(results),
        "buy_ob_count": sum(1 for r in results if r["status"] == "BUY_OB"),
        "in_ob_count": sum(1 for r in results if r["status"] == "IN_OB"),
        "buy_2a_count": sum(1 for r in results if r["status"] == "BUY_2A"),
        "long_count": sum(1 for r in results if r["trend_state"] == 1),
        "data": results,
    }

    os.makedirs("docs", exist_ok=True)
    with open("docs/signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"掃描完成：共 {len(results)} 隻港股通股票。")


if __name__ == "__main__":
    main()
