"""
Technical indicator feature engineering using the `ta` library.
"""

import pandas as pd
import numpy as np
import ta
from ta.trend import MACD, EMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_index()
    close = df["close"]
    high  = df["high"]
    low   = df["low"]
    vol   = df["volume"]

    for w in [9, 21, 50]:
        df[f"ema_{w}"] = EMAIndicator(close, window=w).ema_indicator()

    macd_obj = MACD(close)
    df["macd"]        = macd_obj.macd()
    df["macd_signal"] = macd_obj.macd_signal()
    df["macd_hist"]   = macd_obj.macd_diff()

    df["rsi_14"] = RSIIndicator(close, window=14).rsi()
    stoch = StochasticOscillator(high, low, close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    bb = BollingerBands(close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_pct"]   = bb.bollinger_pband()
    df["bb_width"] = bb.bollinger_wband()
    df["atr_14"]   = AverageTrueRange(high, low, close, window=14).average_true_range()

    df["vol_ma_20"] = vol.rolling(20).mean()
    df["vol_ratio"] = vol / (df["vol_ma_20"] + 1e-8)

    for lag in [1, 2, 3, 5, 10]:
        df[f"return_lag_{lag}"] = close.pct_change(lag)

    for w in [5, 10, 20]:
        df[f"rolling_mean_{w}"] = close.rolling(w).mean()
        df[f"rolling_std_{w}"]  = close.rolling(w).std()
        df[f"rolling_max_{w}"]  = close.rolling(w).max()
        df[f"rolling_min_{w}"]  = close.rolling(w).min()

    df["target_return"]    = close.pct_change(1).shift(-1)
    df["target_direction"] = (df["target_return"] > 0).astype(int)

    df.dropna(inplace=True)
    return df


def create_sequences(df: pd.DataFrame, seq_len: int = 60, target: str = "target_return"):
    feature_cols = [c for c in df.columns
                    if c not in ["target_return", "target_direction", "ticker"]]
    X_raw = df[feature_cols].values
    y_raw = df[target].values

    X, y = [], []
    for i in range(seq_len, len(X_raw)):
        X.append(X_raw[i - seq_len: i])
        y.append(y_raw[i])

    return np.array(X), np.array(y), feature_cols
