"""
Exploratory Data Analysis — Bitcoin Historical Price Data

Run: python notebooks/eda.py
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_preprocessing import download_bitcoin_data, load_data, clean_data, convert_dates
from src.feature_engineering import engineer_features


def run_eda():
    RAW_PATH = "data/raw/bitcoin_data.csv"
    SAVE_DIR = "static/graphs"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load data
    if not os.path.exists(RAW_PATH):
        print("[INFO] Downloading Bitcoin data for EDA...")
        download_bitcoin_data(save_path=RAW_PATH)

    df = load_data(RAW_PATH)
    df = clean_data(df)
    df = convert_dates(df)

    print("=" * 50)
    print("BITCOIN DATA — EXPLORATORY ANALYSIS")
    print("=" * 50)

    print(f"\nShape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nBasic Statistics:\n{df.describe()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nDate Range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")

    # --- Price History ---
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["Date"], df["Close"], color="#F7931A", linewidth=1.5)
    ax.set_title("Bitcoin Closing Price Over Time", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "eda_price_history.png"), dpi=150)
    plt.close()
    print(f"\n[SAVED] eda_price_history.png")

    # --- Volume ---
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(df["Date"], df["Volume"], color="#2196F3", alpha=0.6, width=2)
    ax.set_title("Bitcoin Trading Volume", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "eda_volume.png"), dpi=150)
    plt.close()
    print("[SAVED] eda_volume.png")

    # --- Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["Close"], bins=60, color="#F7931A", alpha=0.75, edgecolor="white")
    axes[0].set_title("Close Price Distribution", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Price (USD)")
    axes[0].grid(True, alpha=0.3, axis="y")

    daily_returns = df["Close"].pct_change().dropna()
    axes[1].hist(daily_returns, bins=80, color="#4CAF50", alpha=0.75, edgecolor="white")
    axes[1].set_title("Daily Returns Distribution", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Return (%)")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "eda_distributions.png"), dpi=150)
    plt.close()
    print("[SAVED] eda_distributions.png")

    # --- Correlation Heatmap ---
    df_feat = engineer_features(df.copy())
    numeric_cols = df_feat.select_dtypes(include=[np.number]).columns
    corr = df_feat[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(16, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap="RdYlGn", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "eda_correlation.png"), dpi=150)
    plt.close()
    print("[SAVED] eda_correlation.png")

    # --- Rolling Statistics ---
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["Date"], df["Close"], label="Close", color="#F7931A", linewidth=1.5)
    ax.plot(df["Date"], df["Close"].rolling(30).mean(), label="30-day MA", color="#2196F3", linewidth=1.5)
    ax.plot(df["Date"], df["Close"].rolling(90).mean(), label="90-day MA", color="#FF5722", linewidth=1.5)
    ax.fill_between(
        df["Date"],
        df["Close"].rolling(30).mean() - df["Close"].rolling(30).std(),
        df["Close"].rolling(30).mean() + df["Close"].rolling(30).std(),
        alpha=0.1, color="#2196F3"
    )
    ax.set_title("Price with Rolling Statistics", fontsize=16, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "eda_rolling_stats.png"), dpi=150)
    plt.close()
    print("[SAVED] eda_rolling_stats.png")

    print("\n" + "=" * 50)
    print("EDA COMPLETE — All plots saved to static/graphs/")
    print("=" * 50)


if __name__ == "__main__":
    run_eda()
