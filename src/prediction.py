import numpy as np
import pandas as pd


def predict_linear_regression(model, last_features, days=7):
    predictions = []
    current_features = last_features.copy().flatten()

    for _ in range(days):
        pred = model.predict(current_features.reshape(1, -1))[0]
        predictions.append(pred)
        current_features = np.roll(current_features, -1)
        current_features[-1] = pred

    return np.array(predictions)


def predict_lstm(model, last_sequence, days=7, scaler=None):
    predictions = []
    current_sequence = last_sequence.copy()

    for _ in range(days):
        pred = model.predict(current_sequence.reshape(1, *current_sequence.shape), verbose=0)
        predictions.append(pred[0, 0])
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1, 0] = pred[0, 0]

    predictions = np.array(predictions)

    if scaler is not None:
        predictions = scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()

    return predictions


def generate_future_dates(last_date, days):
    if isinstance(last_date, str):
        last_date = pd.to_datetime(last_date)
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq="D")
    return future_dates


def format_predictions(dates, prices, model_name):
    return pd.DataFrame({
        "Date": dates,
        "Predicted_Price": np.round(prices, 2),
        "Model": model_name
    })
