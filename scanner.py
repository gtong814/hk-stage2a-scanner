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

# 備用核心港股通名單（當 akshare 無法存取時使用）
FALLBACK_HK_STOCKS = {
    "0700.HK": "騰訊控股", "9988.HK": "阿里巴巴-W", "3690.HK": "美團-W",
    "1810.HK": "小米集團-W", "1211.HK": "比亞迪股份", "0941.HK": "中國移動",
    "0883.HK": "中國海洋石油", "0939.HK": "建設銀行", "0005.HK": "匯豐控股",
    "0388.HK": "香港交易所", "1299.HK": "友邦保險", "9618.HK": "京東集團-SW",
    "9999.HK": "網易-S", "2020.HK": "安踏體育", "0981.HK": "中芯國際",
    "2318.HK": "中國平安", "0386.HK": "中國石油化工", "1088.HK": "中國神華",
    "0992.HK": "聯想集團", "2269.HK": "藥明生物"
}


def get_hk_connect_stocks(limit=150):
    """獲取港股通成分股列表，轉換為 Yahoo Finance 格式 (xxxx.HK)"""
    try:
        import akshare as ak
        df = ak.stock_hk_ggt_components_em()
        stocks = {}
        for _, row in df.head(limit).iterrows():
            code = str(row["代码"]).zfill(5)
            # Yahoo Finance 港股為 4 位數（若首位為 0 則去掉）
            yf_code = f"{code[1:] if code.startswith('0') else code}.HK"
            stocks[yf_code] = str(row["名称"])
        if stocks:
            return stocks
    except Exception as e:
        print(f"無法從 AkShare 獲取港股通名單，改用備用名單: {e}")
    return FALLBACK_HK_STOCKS


def calc_supertrend(df: pd.DataFrame, factor: float, atr_period: int):
    """精準還原 TradingView ta.supertrend(factor, atrPeriod)"""
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    # TradingView ATR 使用 Wilder's RMA (alpha = 1 / period)
    atr = tr.ewm(alpha=1 / atr_period, adjust=False).mean()
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + factor * atr
    lower_basic = hl2 - factor * atr

    n = len(df)
    upper = np.zeros(n)
    lower = np.zeros(n)
    direction = np.ones(n)  # 1 = 下降, -1 = 上升（與 Pine Script 一致）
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

    return pd.Series(supertrend, index=df.index), pd.Series(direction, index=df.index)


def analyze_stock(ticker: str, name: str):
    df = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=True)
    if df.empty or len(df) < STAGE_LEN + 10:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    supertrend, direction = calc_supertrend(df, FACTOR, ATR_PERIOD)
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

    # 計算連續確認 K 線數
    up_streak = is_up.groupby((~is_up).cumsum()).cumsum()
    down_streak = is_down.groupby((~is_down).cumsum()).cumsum()
    up_confirmed = up_streak >= CONFIRM_BARS
    down_confirmed = down_streak >= CONFIRM_BARS

    raw_buy = is_stage2a & up_confirmed & (df["Close"] > ema20) & ema_up & vol_ok
    raw_sell = (down_confirmed & (df["Close"] < ema20) & ema_down) | (
        (df["Close"] < stage_ma) & (df["Close"].shift(1) < stage_ma.shift(1))
    )

    # 狀態鎖定 (State Machine)
    trend_state = 0
    last_signal = "HOLD"
    last_signal_date = ""

    for i in range(len(df)):
        if raw_buy.iloc[i] and trend_state != 1:
            trend_state = 1
            last_signal = "BUY_2A"
            last_signal_date = df.index[i].strftime("%Y-%m-%d")
        elif raw_sell.iloc[i] and trend_state == 1:
            trend_state = 0
            last_signal = "SELL"
            last_signal_date = df.index[i].strftime("%Y-%m-%d")

    latest = df.iloc[-1]
    prev_close = df["Close"].iloc[-2]
    chg_pct = (latest["Close"] - prev_close) / prev_close * 100

    # 判斷當日是否剛觸發訊號
    today_str = df.index[-1].strftime("%Y-%m-%d")
    status = "HOLD_LONG" if trend_state == 1 else "WATCH"
    if last_signal_date == today_str:
        status = last_signal

    return {
        "ticker": ticker,
        "name": name,
        "close": round(float(latest["Close"]), 2),
        "chg_pct": round(float(chg_pct), 2),
        "stage_ma": round(float(stage_ma.iloc[-1]), 2),
        "ema20": round(float(ema20.iloc[-1]), 2),
        "supertrend": round(float(supertrend.iloc[-1]), 2),
        "ext_pct": round(float(ext_pct.iloc[-1]), 2),
        "is_stage2a": bool(is_stage2a.iloc[-1]),
        "trend_state": trend_state,
        "status": status,
        "last_signal": last_signal,
        "last_signal_date": last_signal_date,
    }


def main():
    stocks = get_hk_connect_stocks(limit=150)
    results = []

    for ticker, name in stocks.items():
        try:
            res = analyze_stock(ticker, name)
            if res:
                results.append(res)
        except Exception as e:
            print(f"跳過 {ticker}: {e}")

    # 依訊號優先順序排序：今日 BUY_2A > 持倉中 (HOLD_LONG) > Stage 2A 觀察 > 其他
    priority = {"BUY_2A": 0, "SELL": 1, "HOLD_LONG": 2, "WATCH": 3}
    results.sort(key=lambda x: (priority.get(x["status"], 9), -int(x["is_stage2a"]), x["ext_pct"]))

    hkt = timezone(timedelta(hours=8))
    output = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "total_scanned": len(results),
        "buy_count": sum(1 for r in results if r["status"] == "BUY_2A"),
        "long_count": sum(1 for r in results if r["trend_state"] == 1),
        "stage2a_count": sum(1 for r in results if r["is_stage2a"]),
        "data": results,
    }

    os.makedirs("docs", exist_ok=True)
    with open("docs/signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"掃描完成：共 {len(results)} 隻港股通股票。")


if __name__ == "__main__":
    main()
