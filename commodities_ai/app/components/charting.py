
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

def plot_candlestick_with_indicators(data, ticker):
    """
    Creates a candlestick chart with Bollinger Bands and EMAs.
    """
    df = data.tail(150) # Last 150 days for better visibility
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.03, subplot_titles=(f'{ticker} Price & Indicators', 'Volume'), 
                        row_width=[0.2, 0.7])

    # Candlestick
    fig.add_trace(go.Candlestick(x=df.index,
                                 open=df['Open'],
                                 high=df['High'],
                                 low=df['Low'],
                                 close=df['Close'],
                                 name='OHLC'), 
                  row=1, col=1)

    # EMAs
    fig.add_trace(go.Scatter(x=df.index, y=df['ema_9'], line=dict(color='orange', width=1), name='EMA 9'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['ema_21'], line=dict(color='blue', width=1), name='EMA 21'), row=1, col=1)

    # Bollinger Bands
    fig.add_trace(go.Scatter(x=df.index, y=df['bb_high'], line=dict(color='gray', width=1, dash='dot'), name='BB High'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['bb_low'], line=dict(color='gray', width=1, dash='dot'), fill='tonexty', fillcolor='rgba(128,128,128,0.1)', name='BB Low'), row=1, col=1)

    # Volume
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'], showlegend=False), row=2, col=1)

    # Update layout
    fig.update_layout(
        title=f"{ticker} Technical Analysis",
        yaxis_title='Price',
        xaxis_rangeslider_visible=False,
        height=700,
        template='plotly_dark'
    )
    return fig

def plot_rsi(data):
    """
    Plots RSI.
    """
    df = data.tail(150)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['rsi'], name='RSI', line=dict(color='purple')))
    
    # Add overbought/oversold lines
    fig.add_hline(y=70, line_dash="dash", line_color="red")
    fig.add_hline(y=30, line_dash="dash", line_color="green")
    
    fig.update_layout(title="Relative Strength Index (RSI)", yaxis_title="RSI", height=300, template='plotly_dark')
    return fig

def plot_macd(data):
    """
    Plots MACD.
    """
    df = data.tail(150)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['macd'], name='MACD', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=df.index, y=df['macd_signal'], name='Signal', line=dict(color='orange')))
    fig.add_trace(go.Bar(x=df.index, y=df['macd_diff'], name='Histogram', marker_color='gray'))
    
    fig.update_layout(title="MACD", yaxis_title="Value", height=300, template='plotly_dark')
    return fig

def plot_prediction_vs_actual(y_true, y_pred, title="Prediction vs Actual"):
    """
    Plots the comparison between real info and predictions.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=y_true, mode='lines', name='Actual', line=dict(color='green')))
    fig.add_trace(go.Scatter(y=y_pred, mode='lines', name='Predicted', line=dict(color='red', dash='dash')))
    
    fig.update_layout(
        title=title,
        xaxis_title="Days (Test Set)",
        yaxis_title="Price",
        height=400,
        template='plotly_dark'
    )
    return fig

def plot_moving_averages(data, ticker):
    """
    Plots Price with SMA 200 and EMA 50 for Trend Analysis.
    """
    df = data.tail(300) # Longer timeframe for SMA 200
    fig = go.Figure()

    # Price
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Price', line=dict(color='gray', width=1)))

    # SMA 200 (Long term Trend)
    fig.add_trace(go.Scatter(x=df.index, y=df['sma_200'], mode='lines', name='SMA 200 (Trend)', line=dict(color='red', width=2)))

    # EMA 50 (Medium term Trend)
    fig.add_trace(go.Scatter(x=df.index, y=df['ema_50'], mode='lines', name='EMA 50 (Trend)', line=dict(color='cyan', width=2)))

    fig.update_layout(
        title=f"{ticker} Trend Analysis (SMA 200 & EMA 50)",
        yaxis_title='Price',
        height=500,
        template='plotly_dark',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def plot_obv(data):
    """
    Plots On Balance Volume (OBV).
    """
    df = data.tail(150)
    fig = go.Figure()

    fig.add_trace(go.Scatter(x=df.index, y=df['obv'], mode='lines', name='OBV', \
                             line=dict(color='yellow', width=2), fill='tozeroy', fillcolor='rgba(255, 255, 0, 0.1)'))
    
    fig.update_layout(
        title="On Balance Volume (OBV) - Volume Trend",
        yaxis_title='OBV',
        height=300,
        template='plotly_dark'
    )
    return fig

def plot_market_index(data, name):
    """
    Plots a market index (DXY, GSCI, VIX).
    """
    df = data.tail(150)
    fig = go.Figure()
    
    color_map = {
        "DXY (Dollar Index)": "green",
        "S&P GSCI (Commodities)": "orange",
        "VIX (Volatility)": "red"
    }
    color = color_map.get(name, "blue")

    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name=name, line=dict(color=color, width=2)))
    
    fig.update_layout(
        title=f"{name} Performance",
        yaxis_title='Price',
        height=350,
        template='plotly_dark'
    )
    return fig
