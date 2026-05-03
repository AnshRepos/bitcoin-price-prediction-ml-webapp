import os
import sys
import numpy as np
import pandas as pd

from src.data_preprocessing import download_bitcoin_data, preprocess_pipeline
from src.feature_engineering import engineer_features
from src.model_training import (
    prepare_regression_data, train_linear_regression,
    prepare_lstm_data, train_lstm_model, save_model
)
from src.evaluation import calculate_metrics, plot_predictions, plot_training_history, compare_models
from src.prediction import predict_lstm, predict_linear_regression, generate_future_dates, format_predictions


RAW_DATA_PATH = "data/raw/bitcoin_data.csv"
PROCESSED_DATA_PATH = "data/processed/processed_data.csv"
MODELS_DIR = "models"
GRAPHS_DIR = "static/graphs"


def run_pipeline(forecast_days=30, lstm_epochs=50, lstm_lookback=60):
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)

    print("=" * 60)
    print("  BITCOIN PRICE PREDICTION PIPELINE")
    print("=" * 60)

    # --- Step 1: Download Data ---
    print("\n[1/7] Downloading Bitcoin data...")
    if not os.path.exists(RAW_DATA_PATH):
        download_bitcoin_data(save_path=RAW_DATA_PATH)
    else:
        print(f"[INFO] Using existing data at {RAW_DATA_PATH}")

    # --- Step 2: Preprocess ---
    print("\n[2/7] Preprocessing data...")
    df = preprocess_pipeline(RAW_DATA_PATH)

    # --- Step 3: Feature Engineering ---
    print("\n[3/7] Engineering features...")
    df_features = engineer_features(df)
    print(f"[INFO] Features: {list(df_features.columns)}")
    print(f"[INFO] Shape: {df_features.shape}")

    # --- Step 4: Train Linear Regression ---
    print("\n[4/7] Training Linear Regression...")
    X_train_lr, X_test_lr, y_train_lr, y_test_lr, feature_cols = prepare_regression_data(df_features)

    lr_model = train_linear_regression(X_train_lr, y_train_lr)
    save_model(lr_model, "linear_regression", MODELS_DIR)

    lr_preds = lr_model.predict(X_test_lr)
    lr_metrics = calculate_metrics(y_test_lr, lr_preds)
    print(f"[INFO] Linear Regression Metrics: {lr_metrics}")

    plot_predictions(y_test_lr, lr_preds, "Linear Regression", GRAPHS_DIR)

    # --- Step 5: Train LSTM ---
    print("\n[5/7] Training LSTM model...")
    close_series = df["Close"]
    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, scaler = prepare_lstm_data(
        close_series, lookback=lstm_lookback
    )

    lstm_model, history = train_lstm_model(
        X_train_lstm, y_train_lstm,
        X_val=X_test_lstm, y_val=y_test_lstm,
        epochs=lstm_epochs
    )
    save_model(lstm_model, "lstm_model", MODELS_DIR)

    lstm_preds_scaled = lstm_model.predict(X_test_lstm, verbose=0)
    lstm_preds = scaler.inverse_transform(lstm_preds_scaled).flatten()
    lstm_actual = scaler.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()

    lstm_metrics = calculate_metrics(lstm_actual, lstm_preds)
    print(f"[INFO] LSTM Metrics: {lstm_metrics}")

    plot_predictions(lstm_actual, lstm_preds, "LSTM", GRAPHS_DIR)
    plot_training_history(history, GRAPHS_DIR)

    # --- Step 6: Model Comparison ---
    print("\n[6/7] Comparing models...")
    all_results = {
        "Linear Regression": lr_metrics,
        "LSTM": lstm_metrics
    }
    compare_models(all_results, GRAPHS_DIR)

    print("\n" + "-" * 40)
    print("MODEL COMPARISON")
    print("-" * 40)
    comparison_df = pd.DataFrame(all_results).T
    print(comparison_df.to_string())

    # --- Step 7: Future Predictions ---
    print(f"\n[7/7] Predicting next {forecast_days} days...")
    last_date = pd.to_datetime(df["Date"].iloc[-1])

    last_sequence = X_test_lstm[-1]
    lstm_future = predict_lstm(lstm_model, last_sequence, days=forecast_days, scaler=scaler)
    future_dates = generate_future_dates(last_date, forecast_days)
    lstm_forecast_df = format_predictions(future_dates, lstm_future, "LSTM")

    last_lr_features = X_test_lr[-1]
    lr_future = predict_linear_regression(lr_model, last_lr_features, days=forecast_days)
    lr_forecast_df = format_predictions(future_dates, lr_future, "Linear Regression")

    forecast_df = pd.concat([lstm_forecast_df, lr_forecast_df], ignore_index=True)
    forecast_df.to_csv("data/processed/future_predictions.csv", index=False)

    print("\n" + "=" * 60)
    print("  LSTM FORECAST")
    print("=" * 60)
    print(lstm_forecast_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Models saved to:       {MODELS_DIR}/")
    print(f"  Graphs saved to:       {GRAPHS_DIR}/")
    print(f"  Predictions saved to:  data/processed/future_predictions.csv")
    print(f"  Run the web app:       streamlit run app/app.py")

    return all_results, forecast_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bitcoin Price Prediction Pipeline")
    parser.add_argument("--days", type=int, default=30, help="Number of days to forecast")
    parser.add_argument("--epochs", type=int, default=50, help="LSTM training epochs")
    parser.add_argument("--lookback", type=int, default=60, help="LSTM lookback window")
    args = parser.parse_args()

    run_pipeline(forecast_days=args.days, lstm_epochs=args.epochs, lstm_lookback=args.lookback)
