import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os


def prepare_regression_data(df, target="Close", test_size=0.2):
    exclude_cols = ["Date", target, "Price_Change", "Price_Change_Pct"]
    feature_columns = [col for col in df.columns if col not in exclude_cols]

    X = df[feature_columns].values
    y = df[target].values

    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    return X_train, X_test, y_train, y_test, feature_columns


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def prepare_lstm_data(series, lookback=60, test_size=0.2):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(series.values.reshape(-1, 1))

    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i, 0])
        y.append(scaled_data[i, 0])

    X = np.array(X)
    y = np.array(y)

    X = X.reshape(X.shape[0], X.shape[1], 1)

    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    return X_train, X_test, y_train, y_test, scaler


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_lstm_model(X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32):
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_lstm_model(input_shape)

    callbacks = [
        EarlyStopping(
            monitor="val_loss" if X_val is not None else "loss",
            patience=10,
            restore_best_weights=True
        )
    ]

    validation_data = (X_val, y_val) if X_val is not None else None

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        callbacks=callbacks,
        verbose=1
    )

    return model, history


def save_model(model, model_name, save_dir="models"):
    os.makedirs(save_dir, exist_ok=True)

    if isinstance(model, LinearRegression):
        filepath = os.path.join(save_dir, f"{model_name}.pkl")
        joblib.dump(model, filepath)
    else:
        filepath = os.path.join(save_dir, f"{model_name}.keras")
        model.save(filepath)

    print(f"[INFO] Model saved -> {filepath}")
    return filepath


def load_saved_model(model_name, model_dir="models"):
    pkl_path = os.path.join(model_dir, f"{model_name}.pkl")
    keras_path = os.path.join(model_dir, f"{model_name}.keras")

    if os.path.exists(pkl_path):
        return joblib.load(pkl_path)
    elif os.path.exists(keras_path):
        return tf.keras.models.load_model(keras_path)
    else:
        raise FileNotFoundError(f"No saved model found for '{model_name}'")
