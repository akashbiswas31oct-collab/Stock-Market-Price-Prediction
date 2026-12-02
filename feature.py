# features.py

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "Open_vs_PrevClose",

    "Close_vs_SMA20",
    "SMA50_vs_SMA200",

    "BB_pct",

    "RSI_14",
    "RSI_14_lag1",

    "MACD_hist_norm",
    "MACD_hist_lag1",

    "Return_1d",
    "Return_5d",
    "Return_21d",

    "Momentum_10d",

    "Vol_20d",
    "Vol_ratio",

    "Vol_price_ratio",

    "HL_spread",
    "Body_size",

    "DOW_0",
    "DOW_1",
    "DOW_2",
    "DOW_3",
    "DOW_4",
]


# ==================================================
# RSI
# ==================================================
def calculate_rsi(close, period=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    return rsi


# ==================================================
# MACD
# ==================================================
def calculate_macd(close):
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    hist = macd - signal

    return hist


# ==================================================
# BUILD FEATURES
# ==================================================
def build_features(df):

    data = df.copy()

    # ------------------------------------------------
    # Moving Averages
    # ------------------------------------------------
    data["SMA20"] = data["Close"].rolling(20).mean()
    data["SMA50"] = data["Close"].rolling(50).mean()
    data["SMA200"] = data["Close"].rolling(200).mean()

    # ------------------------------------------------
    # Previous Close
    # ------------------------------------------------
    data["Prev_Close"] = data["Close"].shift(1)

    data["Open_vs_PrevClose"] = (
        (data["Open"] - data["Prev_Close"])
        / data["Prev_Close"]
    )

    # ------------------------------------------------
    # Trend Features
    # ------------------------------------------------
    data["Close_vs_SMA20"] = (
        (data["Close"] - data["SMA20"])
        / data["SMA20"]
    )

    data["SMA50_vs_SMA200"] = (
        (data["SMA50"] - data["SMA200"])
        / data["SMA200"]
    )

    # ------------------------------------------------
    # Bollinger Bands
    # ------------------------------------------------
    rolling_std = data["Close"].rolling(20).std()

    upper = data["SMA20"] + 2 * rolling_std
    lower = data["SMA20"] - 2 * rolling_std

    data["BB_pct"] = (
        (data["Close"] - lower)
        / (upper - lower)
    )

    # ------------------------------------------------
    # RSI
    # ------------------------------------------------
    data["RSI_14"] = calculate_rsi(data["Close"], 14)

    data["RSI_14_lag1"] = (
        data["RSI_14"].shift(1)
    )

    # ------------------------------------------------
    # MACD
    # ------------------------------------------------
    macd_hist = calculate_macd(data["Close"])

    data["MACD_hist_norm"] = (
        macd_hist / data["Close"]
    )

    data["MACD_hist_lag1"] = (
        data["MACD_hist_norm"].shift(1)
    )

    # ------------------------------------------------
    # Returns
    # ------------------------------------------------
    data["Return_1d"] = data["Close"].pct_change(1)

    data["Return_5d"] = data["Close"].pct_change(5)

    data["Return_21d"] = data["Close"].pct_change(21)

    # ------------------------------------------------
    # Momentum
    # ------------------------------------------------
    data["Momentum_10d"] = (
        data["Close"] / data["Close"].shift(10)
    ) - 1

    # ------------------------------------------------
    # Volatility
    # ------------------------------------------------
    daily_ret = data["Close"].pct_change()

    data["Vol_20d"] = (
        daily_ret.rolling(20).std()
    )

    avg_vol_20 = (
        data["Volume"].rolling(20).mean()
    )

    data["Vol_ratio"] = (
        data["Volume"] / avg_vol_20
    )

    # ------------------------------------------------
    # Volume × Price
    # ------------------------------------------------
    data["Vol_price_ratio"] = (
        (data["Volume"] * data["Close"])
        / (avg_vol_20 * data["SMA20"])
    )

    # ------------------------------------------------
    # Candle Features
    # ------------------------------------------------
    data["HL_spread"] = (
        (data["High"] - data["Low"])
        / data["Close"]
    )

    data["Body_size"] = (
        (data["Close"] - data["Open"])
        / data["Open"]
    )

    # ------------------------------------------------
    # Day of Week (One-Hot Encoding)
    # ------------------------------------------------
    dow = pd.get_dummies(
        data.index.dayofweek,
        prefix="DOW"
    )

    dow.index = data.index

    data = pd.concat(
        [data, dow],
        axis=1
    )

    # Ensure all weekday columns exist
    for i in range(5):
        col = f"DOW_{i}"
        if col not in data.columns:
            data[col] = 0

    # ------------------------------------------------
    # Target (Next Day Return)
    # ------------------------------------------------
    data["Target"] = (
        data["Close"].shift(-1)
        / data["Close"]
    ) - 1

    # ------------------------------------------------
    # Cleanup
    # ------------------------------------------------
    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    data.dropna(inplace=True)

    return data