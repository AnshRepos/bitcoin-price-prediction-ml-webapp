<div align="center">

# ₿ Bitcoin Price Prediction

### Machine Learning & Web Application

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

A full-stack machine learning application that predicts future Bitcoin prices using historical time-series data with **Linear Regression** and **LSTM** deep learning models.

[Features](#-features) •
[Tech Stack](#-tech-stack) •
[Installation](#-installation) •
[Usage](#-usage) •
[Project Structure](#-project-structure)

</div>

---

## 🎯 Overview

This project implements an end-to-end machine learning pipeline for Bitcoin price prediction. It fetches historical BTC-USD data, performs feature engineering with technical indicators, trains multiple models, evaluates performance, and serves predictions through a modern Streamlit web application.

---

## ✨ Features

- **Automated Data Pipeline** — Downloads Bitcoin data via yfinance / CoinGecko with synthetic fallback
- **Feature Engineering** — Moving Averages, EMA, RSI, MACD, Bollinger Bands, Lag Features, Volatility
- **Dual Model Training** — Linear Regression (baseline) + LSTM (deep learning)
- **Comprehensive Evaluation** — MAE, RMSE, R² Score, MAPE with interactive visualizations
- **Future Forecasting** — Predict Bitcoin prices for 7–90 days ahead
- **Interactive Web App** — Streamlit-based UI with dark theme, Plotly charts, and real-time training
- **Model Comparison** — Side-by-side performance metrics and prediction charts
- **CSV Upload** — Use your own dataset or the built-in data downloader

---

## 🛠 Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.9+ |
| **ML / DL** | scikit-learn, TensorFlow / Keras |
| **Data** | pandas, NumPy, yfinance |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Web App** | Streamlit |
| **Data Source** | Yahoo Finance, CoinGecko API |

---

## 📦 Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/bitcoin-price-prediction.git
cd bitcoin-price-prediction

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Option 1: Run the Full Pipeline (CLI)

```bash
python main.py --days 30 --epochs 50 --lookback 60
```

**Arguments:**
| Flag | Description | Default |
|------|-------------|---------|
| `--days` | Number of days to forecast | 30 |
| `--epochs` | LSTM training epochs | 50 |
| `--lookback` | LSTM lookback window | 60 |

### Option 2: Launch the Web Application

```bash
streamlit run app/app.py
```

Then open `http://localhost:8501` in your browser.

**Web App Workflow:**
1. Click **Load & Process Data** to download and preprocess Bitcoin data
2. Explore the candlestick chart and data overview
3. View engineered features (MA, RSI, MACD)
4. Click **Train Models** to train Linear Regression & LSTM
5. Review evaluation metrics and actual-vs-predicted charts
6. View future price predictions and download results as CSV

---

## 📁 Project Structure

```
bitcoin-price-prediction/
│
├── data/
│   ├── raw/                    # Raw downloaded data
│   └── processed/              # Cleaned & feature-engineered data
│
├── notebooks/
│   └── eda.py                  # Exploratory Data Analysis script
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Data loading, cleaning, scaling
│   ├── feature_engineering.py  # Technical indicators & features
│   ├── model_training.py       # LR & LSTM model training
│   ├── evaluation.py           # Metrics & visualization
│   └── prediction.py           # Future price prediction
│
├── models/                     # Saved trained models
│
├── app/
│   └── app.py                  # Streamlit web application
│
├── static/
│   └── graphs/                 # Generated evaluation plots
│
├── main.py                     # CLI pipeline entry point
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Models

### Linear Regression (Baseline)
- Uses engineered features (MA, EMA, RSI, lag features, etc.)
- Fast training, provides a baseline for comparison
- Suitable for understanding linear relationships

### LSTM (Deep Learning)
- 3-layer LSTM architecture (128 → 64 → 32 units)
- Dropout regularization (0.2) to prevent overfitting
- Early stopping with patience of 10 epochs
- Uses MinMax-scaled close prices with configurable lookback window

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error — average magnitude of errors |
| **RMSE** | Root Mean Squared Error — penalizes larger errors |
| **R² Score** | Coefficient of determination — model fit quality |
| **MAPE** | Mean Absolute Percentage Error — percentage accuracy |

---

## 📸 Screenshots

> *Screenshots will be added after running the application.*

| Feature | Preview |
|---------|---------|
| Dashboard Overview | *Coming soon* |
| Candlestick Chart | *Coming soon* |
| Model Evaluation | *Coming soon* |
| Future Predictions | *Coming soon* |

---

## 🔮 Future Improvements

- [ ] Add more models (GRU, Transformer, XGBoost)
- [ ] Real-time price streaming with WebSocket
- [ ] Sentiment analysis from crypto news / Twitter
- [ ] Portfolio optimization module
- [ ] Docker containerization for deployment
- [ ] REST API endpoint for predictions
- [ ] Hyperparameter tuning with Optuna
- [ ] Multi-cryptocurrency support

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. Cryptocurrency markets are highly volatile and unpredictable. Do not use these predictions for actual trading or investment decisions.

---

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">

**Built with ❤️ using Python, TensorFlow & Streamlit**

</div>
