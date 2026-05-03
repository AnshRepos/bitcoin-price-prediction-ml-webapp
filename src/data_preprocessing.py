import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
from datetime import datetime, timedelta

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


def download_bitcoin_data(start_date="2018-01-01", end_date=None, save_path="data/raw/bitcoin_data.csv"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if end_date is None:
        end_date = pd.Timestamp.now().strftime("%Y-%m-%d")

    try:
        if not HAS_YFINANCE:
            raise ImportError("yfinance not installed")
        btc = yf.download("BTC-USD", start=start_date, end=end_date, progress=False)
        if btc.empty:
            raise ValueError("No data returned from yfinance")
        if isinstance(btc.columns, pd.MultiIndex):
            btc.columns = btc.columns.get_level_values(0)
        btc.reset_index(inplace=True)
        btc.to_csv(save_path, index=False)
        print(f"[INFO] Bitcoin data downloaded via yfinance -> {save_path}")
        return btc
    except Exception as e:
        print(f"[WARN] yfinance failed: {e}. Trying CoinGecko API...")
        return _download_from_coingecko(save_path)


def _download_from_coingecko(save_path):
    if not HAS_REQUESTS:
        print("[WARN] requests not installed. Generating synthetic data...")
        return _generate_synthetic_data(save_path)

    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {"vs_currency": "usd", "days": "max", "interval": "daily"}

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        prices = data["prices"]
        volumes = data["total_volumes"]

        df = pd.DataFrame(prices, columns=["Timestamp", "Close"])
        df["Volume"] = [v[1] for v in volumes[:len(df)]]
        df["Date"] = pd.to_datetime(df["Timestamp"], unit="ms")
        df["Open"] = df["Close"].shift(1)
        df["High"] = df["Close"] * (1 + np.random.uniform(0, 0.03, len(df)))
        df["Low"] = df["Close"] * (1 - np.random.uniform(0, 0.03, len(df)))
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()

        df.to_csv(save_path, index=False)
        print(f"[INFO] Bitcoin data downloaded via CoinGecko -> {save_path}")
        return df
    except Exception as e:
        print(f"[WARN] CoinGecko failed: {e}. Generating synthetic data...")
        return _generate_synthetic_data(save_path)


def _generate_synthetic_data(save_path, days=2000):
    np.random.seed(42)
    dates = pd.date_range(end=pd.Timestamp.now(), periods=days, freq="D")
    price = 5000.0
    prices = []

    for _ in range(days):
        change = np.random.normal(0.001, 0.035)
        price *= (1 + change)
        price = max(price, 100)
        prices.append(price)

    df = pd.DataFrame({
        "Date": dates,
        "Open": prices,
        "High": [p * (1 + abs(np.random.normal(0, 0.02))) for p in prices],
        "Low": [p * (1 - abs(np.random.normal(0, 0.02))) for p in prices],
        "Close": prices,
        "Volume": np.random.uniform(1e9, 5e10, days)
    })

    df.to_csv(save_path, index=False)
    print(f"[INFO] Synthetic Bitcoin data generated -> {save_path}")
    return df


def load_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    return df


def clean_data(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df.dropna(how="all", inplace=True)
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def convert_dates(df, date_column="Date"):
    df = df.copy()
    if date_column in df.columns:
        df[date_column] = pd.to_datetime(df[date_column])
        df.sort_values(date_column, inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


def scale_features(df, feature_columns, scaler=None):
    if scaler is None:
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df[feature_columns])
    else:
        scaled_data = scaler.transform(df[feature_columns])

    scaled_df = pd.DataFrame(scaled_data, columns=feature_columns, index=df.index)
    return scaled_df, scaler


def save_processed_data(df, filepath="data/processed/processed_data.csv"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"[INFO] Processed data saved -> {filepath}")


def preprocess_pipeline(filepath="data/raw/bitcoin_data.csv"):
    df = load_data(filepath)
    df = clean_data(df)
    df = convert_dates(df)
    save_processed_data(df)
    return df
