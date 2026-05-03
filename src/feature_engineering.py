import pandas as pd
import numpy as np


def add_moving_averages(df, column="Close", windows=None):
    if windows is None:
        windows = [7, 21, 50]
    df = df.copy()
    for window in windows:
        df[f"MA_{window}"] = df[column].rolling(window=window).mean()
    return df


def add_exponential_moving_averages(df, column="Close", spans=None):
    if spans is None:
        spans = [12, 26]
    df = df.copy()
    for span in spans:
        df[f"EMA_{span}"] = df[column].ewm(span=span, adjust=False).mean()
    return df


def add_rsi(df, column="Close", period=14):
    df = df.copy()
    delta = df[column].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def add_lag_features(df, column="Close", lags=None):
    if lags is None:
        lags = [1, 3, 7, 14]
    df = df.copy()
    for lag in lags:
        df[f"Lag_{lag}"] = df[column].shift(lag)
    return df


def add_price_change(df, column="Close"):
    df = df.copy()
    df["Price_Change"] = df[column].diff()
    df["Price_Change_Pct"] = df[column].pct_change() * 100
    return df


def add_volatility(df, column="Close", window=21):
    df = df.copy()
    df["Volatility"] = df[column].rolling(window=window).std()
    return df


def add_bollinger_bands(df, column="Close", window=20, num_std=2):
    df = df.copy()
    rolling_mean = df[column].rolling(window=window).mean()
    rolling_std = df[column].rolling(window=window).std()
    df["BB_Upper"] = rolling_mean + (num_std * rolling_std)
    df["BB_Lower"] = rolling_mean - (num_std * rolling_std)
    df["BB_Width"] = df["BB_Upper"] - df["BB_Lower"]
    return df


def add_macd(df, column="Close"):
    df = df.copy()
    ema_12 = df[column].ewm(span=12, adjust=False).mean()
    ema_26 = df[column].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
    return df


def engineer_features(df):
    df = add_moving_averages(df)
    df = add_exponential_moving_averages(df)
    df = add_rsi(df)
    df = add_lag_features(df)
    df = add_price_change(df)
    df = add_volatility(df)
    df = add_bollinger_bands(df)
    df = add_macd(df)

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
