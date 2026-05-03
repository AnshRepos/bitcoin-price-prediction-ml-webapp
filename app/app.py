import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
import os
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import (
    download_bitcoin_data, load_data, clean_data, convert_dates,
    scale_features, save_processed_data
)
from src.feature_engineering import engineer_features
from src.model_training import (
    prepare_regression_data, train_linear_regression,
    prepare_lstm_data, train_lstm_model, save_model, load_saved_model
)
from src.evaluation import calculate_metrics, plot_predictions, plot_training_history, compare_models
from src.prediction import predict_lstm, predict_linear_regression, generate_future_dates, format_predictions

# ─── Page Config ───
st.set_page_config(
    page_title="₿ Bitcoin Price Prediction",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #F7931A 0%, #FF6B00 50%, #E8590C 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }

    .sub-header {
        text-align: center;
        color: #9CA3AF;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    .metric-card {
        background: linear-gradient(145deg, #1E1E2E, #2A2A3E);
        border: 1px solid rgba(247, 147, 26, 0.15);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(247, 147, 26, 0.15);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #F7931A;
        margin: 0.5rem 0;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
    }

    .section-divider {
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, rgba(247, 147, 26, 0.3), transparent);
        margin: 2rem 0;
    }

    .stButton > button {
        background: linear-gradient(135deg, #F7931A, #FF6B00) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.7rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        letter-spacing: 0.02em !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(247, 147, 26, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(247, 147, 26, 0.4) !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F0F1A 0%, #1A1A2E 100%);
        border-right: 1px solid rgba(247, 147, 26, 0.1);
    }

    .sidebar-title {
        color: #F7931A;
        font-weight: 700;
        font-size: 1.3rem;
        margin-bottom: 1rem;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #1E1E2E, #2A2A3E);
        border: 1px solid rgba(247, 147, 26, 0.1);
        border-radius: 12px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    defaults = {
        "data_loaded": False,
        "df_raw": None,
        "df_processed": None,
        "df_features": None,
        "lr_model": None,
        "lstm_model": None,
        "lr_metrics": None,
        "lstm_metrics": None,
        "scaler": None,
        "lstm_history": None,
        "X_test_lr": None,
        "y_test_lr": None,
        "X_test_lstm": None,
        "y_test_lstm": None,
        "lr_preds": None,
        "lstm_preds": None,
        "lstm_actual": None,
        "models_trained": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_header():
    st.markdown('<h1 class="main-header">₿ Bitcoin Price Prediction</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Machine Learning–powered forecasting with Linear Regression & LSTM</p>',
        unsafe_allow_html=True
    )
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown('<p class="sidebar-title">⚙️ Configuration</p>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📁 Data Source")
        data_source = st.radio(
            "Choose data source",
            ["Download from Internet", "Upload CSV File"],
            label_visibility="collapsed"
        )

        uploaded_file = None
        if data_source == "Upload CSV File":
            uploaded_file = st.file_uploader("Upload Bitcoin CSV", type=["csv"])

        st.markdown("---")
        st.markdown("### 🧠 Model Settings")
        lstm_epochs = st.slider("LSTM Epochs", 10, 200, 50, step=10)
        lstm_lookback = st.slider("LSTM Lookback Window", 20, 120, 60, step=10)

        st.markdown("---")
        st.markdown("### 🔮 Forecast")
        forecast_days = st.slider("Days to Predict", 7, 90, 30, step=7)

        st.markdown("---")
        st.markdown(
            """
            <div style="text-align: center; color: #6B7280; font-size: 0.8rem; margin-top: 2rem;">
                Built with ❤️ using Streamlit<br>
                Powered by TensorFlow & scikit-learn
            </div>
            """,
            unsafe_allow_html=True
        )

    return data_source, uploaded_file, lstm_epochs, lstm_lookback, forecast_days


def load_and_process_data(data_source, uploaded_file):
    with st.spinner("📥 Loading data..."):
        if data_source == "Upload CSV File" and uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
        else:
            raw_path = "data/raw/bitcoin_data.csv"
            if not os.path.exists(raw_path):
                download_bitcoin_data(save_path=raw_path)
            df = load_data(raw_path)

        df = clean_data(df)
        df = convert_dates(df)
        save_processed_data(df)

        st.session_state.df_raw = df.copy()
        st.session_state.df_processed = df.copy()
        st.session_state.df_features = engineer_features(df.copy())
        st.session_state.data_loaded = True

    return df


def render_data_overview(df):
    st.markdown("## 📊 Data Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Records</div>
            <div class="metric-value">{len(df):,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        latest_price = df["Close"].iloc[-1]
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Latest Close</div>
            <div class="metric-value">${latest_price:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        max_price = df["Close"].max()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">All-Time High</div>
            <div class="metric-value">${max_price:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        date_range = f"{df['Date'].iloc[0].strftime('%b %Y')} – {df['Date'].iloc[-1].strftime('%b %Y')}"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Date Range</div>
            <div class="metric-value" style="font-size:1.1rem;">{date_range}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="BTC-USD",
        increasing_line_color="#26A69A",
        decreasing_line_color="#EF5350"
    ))
    fig.update_layout(
        title=dict(text="Bitcoin Price History", font=dict(size=20, color="#F7931A")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_rangeslider_visible=False,
        height=500,
        margin=dict(l=20, r=20, t=60, b=20),
        font=dict(family="Inter"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 View Raw Data"):
        st.dataframe(df.tail(100), use_container_width=True)


def render_feature_engineering(df_features):
    st.markdown("## 🔧 Engineered Features")
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Moving Averages", "📉 RSI & MACD", "📊 Feature Table"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_features.index, y=df_features["Close"],
                                  name="Close", line=dict(color="#F7931A", width=2)))
        for ma in ["MA_7", "MA_21", "MA_50"]:
            if ma in df_features.columns:
                fig.add_trace(go.Scatter(x=df_features.index, y=df_features[ma],
                                          name=ma, line=dict(width=1.5, dash="dash")))
        fig.update_layout(
            title="Price with Moving Averages",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=400, margin=dict(l=20, r=20, t=60, b=20), font=dict(family="Inter"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            if "RSI" in df_features.columns:
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(x=df_features.index, y=df_features["RSI"],
                                              name="RSI", line=dict(color="#AB47BC", width=2)))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                fig_rsi.update_layout(
                    title="RSI (14)", template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=350, margin=dict(l=20, r=20, t=60, b=20),
                )
                st.plotly_chart(fig_rsi, use_container_width=True)

        with col2:
            if "MACD" in df_features.columns:
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(x=df_features.index, y=df_features["MACD"],
                                               name="MACD", line=dict(color="#2196F3", width=2)))
                fig_macd.add_trace(go.Scatter(x=df_features.index, y=df_features["MACD_Signal"],
                                               name="Signal", line=dict(color="#FF5722", width=1.5)))
                fig_macd.add_trace(go.Bar(x=df_features.index, y=df_features["MACD_Histogram"],
                                           name="Histogram", marker_color="rgba(76, 175, 80, 0.5)"))
                fig_macd.update_layout(
                    title="MACD", template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=350, margin=dict(l=20, r=20, t=60, b=20),
                )
                st.plotly_chart(fig_macd, use_container_width=True)

    with tab3:
        st.dataframe(df_features.tail(50), use_container_width=True)


def train_models(df, df_features, lstm_epochs, lstm_lookback):
    st.markdown("## 🧠 Model Training")
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    progress = st.progress(0, text="Initializing training pipeline...")

    # --- Linear Regression ---
    progress.progress(10, text="Training Linear Regression...")
    X_train_lr, X_test_lr, y_train_lr, y_test_lr, feature_cols = prepare_regression_data(df_features)
    lr_model = train_linear_regression(X_train_lr, y_train_lr)
    save_model(lr_model, "linear_regression")

    lr_preds = lr_model.predict(X_test_lr)
    lr_metrics = calculate_metrics(y_test_lr, lr_preds)
    progress.progress(30, text="Linear Regression trained ✅")

    # --- LSTM ---
    progress.progress(35, text="Preparing LSTM data...")
    close_series = df["Close"]
    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, scaler = prepare_lstm_data(
        close_series, lookback=lstm_lookback
    )

    progress.progress(40, text="Training LSTM (this may take a while)...")
    lstm_model, history = train_lstm_model(
        X_train_lstm, y_train_lstm,
        X_val=X_test_lstm, y_val=y_test_lstm,
        epochs=lstm_epochs
    )
    save_model(lstm_model, "lstm_model")

    lstm_preds_scaled = lstm_model.predict(X_test_lstm, verbose=0)
    lstm_preds = scaler.inverse_transform(lstm_preds_scaled).flatten()
    lstm_actual = scaler.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
    lstm_metrics = calculate_metrics(lstm_actual, lstm_preds)
    progress.progress(90, text="LSTM trained ✅")

    # Save to session
    st.session_state.lr_model = lr_model
    st.session_state.lstm_model = lstm_model
    st.session_state.lr_metrics = lr_metrics
    st.session_state.lstm_metrics = lstm_metrics
    st.session_state.scaler = scaler
    st.session_state.lstm_history = history
    st.session_state.X_test_lr = X_test_lr
    st.session_state.y_test_lr = y_test_lr
    st.session_state.X_test_lstm = X_test_lstm
    st.session_state.y_test_lstm = y_test_lstm
    st.session_state.lr_preds = lr_preds
    st.session_state.lstm_preds = lstm_preds
    st.session_state.lstm_actual = lstm_actual
    st.session_state.models_trained = True

    progress.progress(100, text="All models trained successfully! 🎉")
    time.sleep(1)
    progress.empty()


def render_evaluation():
    st.markdown("## 📈 Model Evaluation")
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    lr_metrics = st.session_state.lr_metrics
    lstm_metrics = st.session_state.lstm_metrics

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Linear Regression")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"${lr_metrics['MAE']:,.2f}")
        m2.metric("RMSE", f"${lr_metrics['RMSE']:,.2f}")
        m3.metric("R² Score", f"{lr_metrics['R2_Score']:.4f}")
        m4.metric("MAPE", f"{lr_metrics['MAPE']:.2f}%")

        fig_lr = go.Figure()
        fig_lr.add_trace(go.Scatter(y=st.session_state.y_test_lr, name="Actual",
                                     line=dict(color="#2196F3", width=2)))
        fig_lr.add_trace(go.Scatter(y=st.session_state.lr_preds, name="Predicted",
                                     line=dict(color="#FF5722", width=2, dash="dash")))
        fig_lr.update_layout(
            title="Linear Regression: Actual vs Predicted",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=400, margin=dict(l=20, r=20, t=60, b=20),
        )
        st.plotly_chart(fig_lr, use_container_width=True)

    with col2:
        st.markdown("### 🧠 LSTM")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"${lstm_metrics['MAE']:,.2f}")
        m2.metric("RMSE", f"${lstm_metrics['RMSE']:,.2f}")
        m3.metric("R² Score", f"{lstm_metrics['R2_Score']:.4f}")
        m4.metric("MAPE", f"{lstm_metrics['MAPE']:.2f}%")

        fig_lstm = go.Figure()
        fig_lstm.add_trace(go.Scatter(y=st.session_state.lstm_actual, name="Actual",
                                       line=dict(color="#2196F3", width=2)))
        fig_lstm.add_trace(go.Scatter(y=st.session_state.lstm_preds, name="Predicted",
                                       line=dict(color="#FF5722", width=2, dash="dash")))
        fig_lstm.update_layout(
            title="LSTM: Actual vs Predicted",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=400, margin=dict(l=20, r=20, t=60, b=20),
        )
        st.plotly_chart(fig_lstm, use_container_width=True)

    # Model comparison
    st.markdown("### 🏆 Model Comparison")
    comparison_data = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "R² Score", "MAPE (%)"],
        "Linear Regression": [lr_metrics["MAE"], lr_metrics["RMSE"], lr_metrics["R2_Score"], lr_metrics["MAPE"]],
        "LSTM": [lstm_metrics["MAE"], lstm_metrics["RMSE"], lstm_metrics["R2_Score"], lstm_metrics["MAPE"]],
    })
    st.dataframe(comparison_data, use_container_width=True, hide_index=True)

    # Training history
    if st.session_state.lstm_history is not None:
        st.markdown("### 📉 LSTM Training History")
        hist = st.session_state.lstm_history.history
        col1, col2 = st.columns(2)

        with col1:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(y=hist["loss"], name="Train Loss", line=dict(color="#2196F3")))
            if "val_loss" in hist:
                fig_loss.add_trace(go.Scatter(y=hist["val_loss"], name="Val Loss", line=dict(color="#FF5722")))
            fig_loss.update_layout(
                title="Loss", template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=350, margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        with col2:
            fig_mae = go.Figure()
            fig_mae.add_trace(go.Scatter(y=hist["mae"], name="Train MAE", line=dict(color="#4CAF50")))
            if "val_mae" in hist:
                fig_mae.add_trace(go.Scatter(y=hist["val_mae"], name="Val MAE", line=dict(color="#FF9800")))
            fig_mae.update_layout(
                title="MAE", template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=350, margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig_mae, use_container_width=True)


def render_predictions(df, forecast_days):
    st.markdown("## 🔮 Future Price Predictions")
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    last_date = pd.to_datetime(df["Date"].iloc[-1])
    future_dates = generate_future_dates(last_date, forecast_days)

    # LSTM prediction
    last_sequence = st.session_state.X_test_lstm[-1]
    lstm_future = predict_lstm(
        st.session_state.lstm_model, last_sequence,
        days=forecast_days, scaler=st.session_state.scaler
    )

    # Linear Regression prediction
    last_lr_features = st.session_state.X_test_lr[-1]
    lr_future = predict_linear_regression(
        st.session_state.lr_model, last_lr_features, days=forecast_days
    )

    # Combined forecast chart
    fig = go.Figure()

    # Historical prices (last 90 days)
    recent = df.tail(90)
    fig.add_trace(go.Scatter(
        x=recent["Date"], y=recent["Close"],
        name="Historical", line=dict(color="#F7931A", width=2.5),
        fill="tozeroy", fillcolor="rgba(247, 147, 26, 0.08)"
    ))

    fig.add_trace(go.Scatter(
        x=future_dates, y=lstm_future,
        name="LSTM Forecast", line=dict(color="#26A69A", width=2.5, dash="dash"),
        fill="tozeroy", fillcolor="rgba(38, 166, 154, 0.08)"
    ))

    fig.add_trace(go.Scatter(
        x=future_dates, y=lr_future,
        name="LR Forecast", line=dict(color="#AB47BC", width=2, dash="dot"),
    ))

    fig.update_layout(
        title=f"Bitcoin Price Forecast — Next {forecast_days} Days",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=500, margin=dict(l=20, r=20, t=60, b=20),
        xaxis_title="Date", yaxis_title="Price (USD)",
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Forecast table
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🧠 LSTM Forecast")
        lstm_df = format_predictions(future_dates, lstm_future, "LSTM")
        st.dataframe(lstm_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### 📊 Linear Regression Forecast")
        lr_df = format_predictions(future_dates, lr_future, "Linear Regression")
        st.dataframe(lr_df, use_container_width=True, hide_index=True)

    # Download button
    combined = pd.concat([lstm_df, lr_df], ignore_index=True)
    csv = combined.to_csv(index=False)
    st.download_button(
        label="📥 Download Predictions as CSV",
        data=csv,
        file_name="bitcoin_predictions.csv",
        mime="text/csv",
    )


# ─── MAIN APP ───
def main():
    init_session_state()
    render_header()

    data_source, uploaded_file, lstm_epochs, lstm_lookback, forecast_days = render_sidebar()

    # --- Data Loading ---
    if not st.session_state.data_loaded:
        st.info("👈 Configure settings in the sidebar, then click **Load Data** below to begin.")

    if st.button("📥 Load & Process Data", use_container_width=True):
        load_and_process_data(data_source, uploaded_file)
        st.rerun()

    if st.session_state.data_loaded:
        df = st.session_state.df_processed
        df_features = st.session_state.df_features

        render_data_overview(df)
        render_feature_engineering(df_features)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if st.button("🚀 Train Models", use_container_width=True, type="primary"):
            train_models(df, df_features, lstm_epochs, lstm_lookback)
            st.rerun()

        if st.session_state.models_trained:
            render_evaluation()
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            render_predictions(df, forecast_days)


if __name__ == "__main__":
    main()
