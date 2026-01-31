
import streamlit as st
import pandas as pd
import time
import os
from services.market_data import MarketDataService
from services.forecasting import ForecastingService
from services.sentiment import SentimentService
from components.charting import plot_candlestick_with_indicators, plot_rsi, plot_macd, plot_prediction_vs_actual, plot_moving_averages, plot_obv, plot_market_index

# Page Config
st.set_page_config(page_title="Commodities AI Trader", layout="wide", page_icon="📈")

# Initialize Services
market_service = MarketDataService()
forecasting_service = ForecastingService(look_back=60)
sentiment_service = SentimentService()

# --- Sidebar ---
st.sidebar.title("🚀 Commodities AI")

# Welcome Section
st.sidebar.markdown(
    """
    ### **Welcome, Trader!** 👋
    This intelligent assistant helps you analyze commodity markets using advanced AI.
    
    **What can this app do?**
    - 📊 **Real-time Data Fetching**: Pulls live data from Yahoo Finance.
    - 📉 **Technical Analysis**: Interactive charts (RSI, MACD, Bollinger, OBV).
    - 🔮 **AI Forecasting**: Predicts next-day prices using Bi-LSTM models.
    - 🌍 **Sentiment Intelligence**: AI Agents analyze global weather & news.
    """
)
st.sidebar.markdown("---")

# Control Panel
st.sidebar.header("⚙️ Control Panel")
ticker_input = st.sidebar.text_input("Commodity Ticker (Yahoo)", value="ZC=F", help="Enter the ticker symbol (e.g., ZC=F for Corn)").strip()
commodity_name = st.sidebar.text_input("Commodity Name", value="Corn", help="Enter the display name").strip()

# Common Tickers Tip
st.sidebar.info(
    """
    **💡 Common Tickers:**
    - 🌽 **Corn**: `ZC=F`
    - 🌱 **Soybean**: `ZS=F`
    - 🌾 **Wheat**: `ZW=F`
    - 🪙 **Gold**: `GC=F`
    """
)

# Support Section
st.sidebar.markdown("---")
st.sidebar.header("🆘 Help & Support")
st.sidebar.markdown("Found a bug or have a suggestion?")
st.sidebar.link_button("📧 Contact Support", "mailto:joaovz2001@gmail.com", help="Click to send an email to the developer")

# --- Main Functions ---
@st.cache_data(ttl=3600*24) # Cache data for 24h
def load_data(ticker):
    return market_service.fetch_data(ticker)

@st.cache_data
def process_data(df):
    return market_service.calculate_indicators(df)

@st.cache_data(ttl=3600*12) # Cache indices for 12h
def load_market_indices():
    return market_service.fetch_market_indices()

def train_model_ui(df):
    """
    Handles model training with progress bar.
    """
    st.write("⚙️ **Preparing Data & Training Model...**")
    
    # Prepare Data
    scaled_features, scaled_target = forecasting_service.prepare_data(df)
    
    # Train/Test Split (Time Series split)
    train_size = int(len(scaled_features) * 0.90)
    
    X, y = forecasting_service.create_sequences(scaled_features, scaled_target)
    
    # Check if we have enough data
    if len(X) < 100:
        st.error("Not enough data to train the model. Try a different ticker or check API.")
        return None, None
    
    train_split = int(len(X) * 0.90)
    X_train, y_train = X[:train_split], y[:train_split]
    X_test, y_test = X[train_split:], y[train_split:]
    
    # Model Building
    forecasting_service.model = forecasting_service.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    
    # Training Loop with Progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # We create a custom callback to update streamlit
    import tensorflow as tf
    class StreamlitCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress = (epoch + 1) / 10 # Assuming 10 epochs for demo speed, usually 50
            if progress > 1.0: progress = 1.0
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch+1}/10 - Loss: {logs['loss']:.4f} - Val Loss: {logs['val_loss']:.4f}")

    # Train
    history = forecasting_service.train_model(X_train, y_train, X_test, y_test, epochs=10, batch_size=32)
    
    progress_bar.progress(100)
    status_text.text("Training Completed! ✅")
    time.sleep(1)
    status_text.empty()
    progress_bar.empty()
    
    return X_test, y_test

# --- App Layout ---
st.title(f"🌾 {commodity_name} AI Trader Dashboard")
st.markdown(f"**Ticker:** `{ticker_input}`")

# 1. Load Data
try:
    with st.spinner('Fetching Market Data...'):
        raw_data = load_data(ticker_input)
        processed_data = process_data(raw_data)
        indices_data = load_market_indices()
        st.success(f"Data loaded: {len(processed_data)} rows.")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Technical Analysis", "🌐 Global Indices", "🔮 AI Forecast", "📰 Sentiment Analysis", "📑 Raw Data"])

# --- Tab 1: Technical Analysis ---
with tab1:
    st.markdown("### 📈 Comprehensive Technical Analysis")
    
    # 1. Main Price Chart with Bollinger & EMA
    st.plotly_chart(plot_candlestick_with_indicators(processed_data, ticker_input), use_container_width=True)
    with st.expander("ℹ️ How to interpret Price & Bollinger Bands"):
        st.write("""
        - **Bollinger Bands**: Determine volatility and potential overbought/oversold levels. 
          - *Squeeze*: Low volatility, often precedes a breakout.
          - *Breakout*: Price crossing bands determines strength.
        - **Candlesticks**: Show price action (Open, High, Low, Close).
        """)

    st.markdown("---")
    
    # 2. Moving Averages Trend
    st.plotly_chart(plot_moving_averages(processed_data, ticker_input), use_container_width=True)
    with st.expander("ℹ️ How to interpret Moving Averages (Trend)"):
        st.write("""
        - **SMA 200 (Red Line)**: Represent the long-term trend. If price is above, bull market; if below, bear market.
        - **EMA 50 (Cyan Line)**: Responds faster to prices.
        - **Golden Cross**: EMA 50 crosses above SMA 200 -> Bullish Signal 🐂.
        - **Death Cross**: EMA 50 crosses below SMA 200 -> Bearish Signal 🐻.
        """)
        
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_rsi(processed_data), use_container_width=True)
        with st.expander("ℹ️ RSI Interpretation"):
            st.write("""
            - **> 70**: Overbought (Risk of pullback).
            - **< 30**: Oversold (Potential bounce).
            - **Divergence**: If price makes new high but RSI does not, reliable sell signal.
            """)
            
    with col2:
        st.plotly_chart(plot_macd(processed_data), use_container_width=True)
        with st.expander("ℹ️ MACD Interpretation"):
            st.write("""
            - **Trend Following**: Signal line crossovers indicate momentum.
            - **Histogram**: Shows strength of the move. Growing bars = gaining momentum.
            """)
            
    st.markdown("---")
    
    # 3. Volume (OBV)
    st.plotly_chart(plot_obv(processed_data), use_container_width=True)
    with st.expander("ℹ️ On Balance Volume (OBV) Interpretation"):
        st.write("""
        - **Volume precedes price**: Rising OBV confirms an uptrend. If price rises but OBV is flat/falling, the trend is weak (Divergence).
        - **Breakouts**: OBV breaking its own resistance often precedes price breakouts.
        """)

# --- Tab 2: Global Indices ---
with tab2:
    st.markdown("### 🌍 Global Market Correlations")
    st.write("Analyze the macro drivers that impact commodity prices.")
    
    col_i1, col_i2, col_i3 = st.columns(3)
    
    with col_i1:
        if "DXY (Dollar Index)" in indices_data:
            st.plotly_chart(plot_market_index(indices_data["DXY (Dollar Index)"], "DXY (Dollar Index)"), use_container_width=True)
            with st.expander("💵 DXY Analysis"):
                st.write("""
                **US Dollar Index**
                - **Correlation**: Historically **Inverse** to Commodities.
                - **Why**: Commodities are priced in USD. Strong Dollar makes them deeper for foreign buyers.
                - **Rule**: DXY ⬆️ -> Commodities ⬇️.
                """)
    
    with col_i2:
        if "S&P GSCI (Commodities)" in indices_data:
            st.plotly_chart(plot_market_index(indices_data["S&P GSCI (Commodities)"], "S&P GSCI"), use_container_width=True)
            with st.expander("🛢️ GSCI Analysis"):
                st.write("""
                **Goldman Sachs Commodity Index**
                - **Correlation**: **Positive**.
                - **Why**: Broad benchmark.
                - **Rule**: If GSCI is rising, the general sector is healthy.
                """)
                
    with col_i3:
        if "VIX (Volatility)" in indices_data:
            st.plotly_chart(plot_market_index(indices_data["VIX (Volatility)"], "VIX (Volatility)"), use_container_width=True)
            with st.expander("😨 VIX Analysis"):
                st.write("""
                **Fear Index (Volatility)**
                - **Behavior**:
                    - **> 30 (Panic)**: Investors flee to Safe Havens (Gold 🪙).
                    - **< 20 (Calm)**: Good for Industrial Commodities (Oil, Copper).
                """)

# --- Tab 3: AI Forecast ---
with tab3:
    # Initialize session state for forecast results if not exists
    if 'forecast_results' not in st.session_state:
        st.session_state['forecast_results'] = {}

    current_ticker = ticker_input

    # Check if we already have results for this ticker
    if current_ticker in st.session_state['forecast_results']:
        st.success(f"✅ Loaded cached model for {current_ticker}")
        results = st.session_state['forecast_results'][current_ticker]
        
        # Display cached results (same logic as below)
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("RMSE", f"{results['rmse']:.4f}")
        col_m2.metric("MAE", f"{results['mae']:.4f}")
        col_m3.metric("MAPE", f"{results['mape']:.4f}%")
        
        st.plotly_chart(plot_prediction_vs_actual(results['y_true'], results['y_pred']), use_container_width=True)
        
        st.info(f"### 🔮 Predicted Price for Next Trading Day: ${results['next_price']:.2f}")
        st.metric("Expected Change", f"{results['change']:.2f}%", delta=f"{results['change']:.2f}%")
        
        if st.button("Retrain Model (Force Update)"):
            del st.session_state['forecast_results'][current_ticker]
            st.rerun()

    else:
        if st.button("Train New LSTM Model"):
            with st.spinner("Training Bi-LSTM Agent... this may take a minute."):
                X_test, y_test = train_model_ui(processed_data)
            
            if X_test is not None:
                # Evaluation
                metrics = forecasting_service.evaluate_model(X_test, y_test)
                
                # Next Day Prediction
                last_sequence = processed_data.drop(columns=['Close', 'High', 'Low', 'Volume', 'day_of_week', 'month', 'day_of_year']).tail(forecasting_service.look_back)
                last_sequence_scaled = forecasting_service.feature_scaler.transform(last_sequence)
                last_sequence_scaled = last_sequence_scaled.reshape(1, forecasting_service.look_back, last_sequence_scaled.shape[1])
                
                next_price = forecasting_service.predict_next_day(last_sequence_scaled)
                current_price = raw_data['Close'].iloc[-1]
                change = ((next_price - current_price) / current_price) * 100
                
                # Save to session state
                st.session_state['forecast_results'][current_ticker] = {
                    'rmse': metrics['RMSE'],
                    'mae': metrics['MAE'],
                    'mape': metrics['MAPE'],
                    'y_true': metrics['y_true'],
                    'y_pred': metrics['y_pred'],
                    'next_price': next_price,
                    'change': change
                }
                st.rerun()
        else:
            st.info("Click the button above to train the model and generate predictions.")

# --- Tab 4: Sentiment ---
with tab4:
    st.write("### 🌍 Global Market Sentiment & Weather Intelligence")
    
    # Initialize session state for sentiment results if not exists
    if 'sentiment_results' not in st.session_state:
        st.session_state['sentiment_results'] = {}
        
    current_ticker = ticker_input
    
    # Check if we already have results for this ticker
    if current_ticker in st.session_state['sentiment_results']:
        st.success(f"✅ Loaded cached sentiment report for {current_ticker}")
        st.markdown(st.session_state['sentiment_results'][current_ticker])
        
        if st.button("Refresh Analysis (Force Update)"):
            del st.session_state['sentiment_results'][current_ticker]
            st.rerun()
            
    else:
        if st.button("Run AI Agents Analysis"):
            with st.spinner("AI Agents are browsing the web... (This may take 1-2 minutes)"):
                report = sentiment_service.get_sentiment_analysis(ticker_input, commodity_name)
                
                # Save to session state
                st.session_state['sentiment_results'][current_ticker] = report
                st.rerun()
        else:
            st.info("Click the button above to launch the AI agents.")


# --- Tab 5: Data ---
with tab5:
    st.dataframe(processed_data.tail(100))
    st.download_button("Download CSV", processed_data.to_csv(), "market_data.csv")

