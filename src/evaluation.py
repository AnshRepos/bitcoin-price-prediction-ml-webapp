import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


def calculate_metrics(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2_Score": round(r2, 4),
        "MAPE": round(mape, 2)
    }


def plot_predictions(y_true, y_pred, model_name, save_dir="static/graphs"):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(14, 6))
    plt.plot(y_true, label="Actual Price", color="#2196F3", linewidth=2)
    plt.plot(y_pred, label="Predicted Price", color="#FF5722", linewidth=2, linestyle="--")
    plt.title(f"{model_name} — Actual vs Predicted Bitcoin Price", fontsize=16, fontweight="bold")
    plt.xlabel("Time Steps", fontsize=12)
    plt.ylabel("Price (USD)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filepath = os.path.join(save_dir, f"{model_name.lower().replace(' ', '_')}_predictions.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath


def plot_training_history(history, save_dir="static/graphs"):
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Training Loss", color="#2196F3", linewidth=2)
    if "val_loss" in history.history:
        axes[0].plot(history.history["val_loss"], label="Validation Loss", color="#FF5722", linewidth=2)
    axes[0].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (MSE)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["mae"], label="Training MAE", color="#4CAF50", linewidth=2)
    if "val_mae" in history.history:
        axes[1].plot(history.history["val_mae"], label="Validation MAE", color="#FF9800", linewidth=2)
    axes[1].set_title("Model MAE", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(save_dir, "lstm_training_history.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath


def compare_models(results, save_dir="static/graphs"):
    os.makedirs(save_dir, exist_ok=True)

    model_names = list(results.keys())
    metrics = ["MAE", "RMSE", "R2_Score", "MAPE"]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2][idx % 2]
        values = [results[m][metric] for m in model_names]
        bars = ax.bar(model_names, values, color=colors[:len(model_names)], alpha=0.85, edgecolor="white")
        ax.set_title(metric, fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val}",
                ha="center", va="bottom", fontweight="bold", fontsize=10
            )

    plt.suptitle("Model Comparison", fontsize=16, fontweight="bold")
    plt.tight_layout()

    filepath = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath
