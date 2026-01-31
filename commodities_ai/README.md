# 🌾 Commodities AI Trading Platform

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> An AI-powered commodities trading analysis platform combining technical analysis, deep learning forecasting, and multi-agent sentiment intelligence to deliver actionable insights for commodity traders.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Technical Stack](#technical-stack)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

The **Commodities AI Trading Platform** is a comprehensive analytical tool designed for commodity traders and analysts. It integrates real-time market data, advanced technical indicators, machine learning forecasting, and AI-powered sentiment analysis to provide a holistic view of commodity markets.

### Key Capabilities

- **📊 Real-time Data Integration**: Fetch live market data from Yahoo Finance for any commodity ticker
- **📈 Advanced Technical Analysis**: RSI, MACD, Bollinger Bands, Moving Averages (SMA/EMA), and OBV
- **🔮 AI Forecasting**: Bidirectional LSTM neural networks for next-day price prediction
- **🌍 Sentiment Intelligence**: Multi-agent AI system analyzing weather patterns and market news
- **🌐 Macro Correlation**: Track DXY (Dollar Index), S&P GSCI, and VIX for market context
- **💾 Session Caching**: Intelligent caching system to preserve analysis across commodity switches

---

## ✨ Features

### 1️⃣ Technical Analysis Dashboard

- **Price Action Charts**: Interactive candlestick charts with volume indicators
- **Trend Analysis**: SMA 200 and EMA 50 with Golden/Death Cross detection
- **Momentum Indicators**: RSI (14) with overbought/oversold zones
- **Volatility Metrics**: Bollinger Bands and ATR
- **Volume Analysis**: On Balance Volume (OBV) for trend confirmation
- **Educational Tooltips**: Built-in explanations for every indicator

### 2️⃣ AI-Powered Forecasting

- **Model**: Bidirectional LSTM with 60-day lookback window
- **Features**: 25+ engineered features including:
  - Technical indicators (RSI, MACD, EMA, SMA, ATR)
  - Seasonality encoding (day, month, year cycles)
  - Lag features and rolling statistics
- **Performance Metrics**: RMSE, MAE, MAPE
- **Next-Day Prediction**: Real-time price forecast with confidence intervals

### 3️⃣ Multi-Agent Sentiment Analysis

The platform employs a coordinated team of AI agents powered by OpenAI GPT models:

- **Climate Intelligence Agent**: Monitors weather anomalies (drought, frost, floods) in major producing regions
- **Market Sentiment Analyst**: Scans USDA/CONAB reports and geopolitical news
- **Editor Agent**: Synthesizes insights into a structured dashboard with sentiment scores (-1 to 1)

**Optimizations:**
- Compressed prompts to reduce token usage
- Strict 7-14 day timeframe to avoid stale data
- Bullet-point format enforcement for clarity

### 4️⃣ Global Market Indices

Track macro drivers that influence commodity prices:

- **DXY (US Dollar Index)**: Inverse correlation indicator
- **S&P GSCI**: Broad commodity sector health
- **VIX (Volatility Index)**: Risk appetite gauge

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit UI Layer                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Tech Charts │  │  AI Forecast │  │  Sentiment   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                      Service Layer                          │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────┐ │
│  │ MarketDataService│  │ForecastingService│  │ Sentiment │ │
│  │ • Fetch Data     │  │ • Bi-LSTM Model  │  │ Service   │ │
│  │ • Indicators     │  │ • Training       │  │ • Agents  │ │
│  │ • Indices        │  │ • Prediction     │  │ • Web Search│ │
│  └──────────────────┘  └──────────────────┘  └───────────┘ │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                      Data Sources                           │
│      Yahoo Finance  │  OpenAI API  │  DuckDuckGo Search    │
└─────────────────────────────────────────────────────────────┘
```

### Design Principles

- **Modularity**: Service-oriented architecture for clean separation of concerns
- **Caching**: Multi-level caching (data, models, sentiment) to optimize performance
- **Scalability**: Docker containerization for easy deployment
- **Explainability**: Educational components for every analysis feature

---

## 🚀 Installation

### Prerequisites

- Docker & Docker Compose
- API Keys:
  - `OPENAI_API_KEY` (for sentiment analysis agents)

### Quick Start

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd new_commodities
   ```

2. **Configure environment variables**
   ```bash
   cd app
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

3. **Build and run with Docker**
   ```bash
   make build
   make run
   ```

   Or manually:
   ```bash
   docker-compose up --build
   ```

4. **Access the application**
   ```
   http://localhost:8501
   ```

### Local Development (Without Docker)

```bash
cd app
pip install -r requirements.txt
streamlit run main.py
```

---

## 📖 Usage

### Analyzing a Commodity

1. **Select Ticker**: Enter a Yahoo Finance ticker (e.g., `ZC=F` for Corn, `GC=F` for Gold)
2. **Technical Analysis**: View real-time charts with indicators
3. **Train Model**: Click "Train New LSTM Model" to generate forecasts
4. **Sentiment Analysis**: Run AI agents for weather & news intelligence
5. **Global Context**: Check DXY, GSCI, and VIX for macro trends

### Common Tickers

| Commodity | Ticker |
|-----------|--------|
| 🌽 Corn   | `ZC=F` |
| 🌱 Soybean| `ZS=F` |
| 🌾 Wheat  | `ZW=F` |
| 🪙 Gold   | `GC=F` |
| 🛢️ Crude Oil | `CL=F` |

### Makefile Commands

```bash
make build    # Build Docker image
make run      # Run the application
make stop     # Stop containers
make clean    # Remove containers and images
make logs     # View container logs
```

---

## 🛠️ Technical Stack

### Core Technologies

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | Streamlit | Interactive web dashboard |
| **Data Source** | yfinance | Market data ingestion |
| **ML Framework** | TensorFlow/Keras | Deep learning models |
| **AI Agents** | phidata + OpenAI | Multi-agent sentiment system |
| **Visualization** | Plotly | Interactive charts |
| **Indicators** | ta-lib (Python) | Technical analysis |

### Dependencies

```
streamlit          # Web framework
pandas             # Data manipulation
numpy              # Numerical computing
yfinance           # Yahoo Finance API
tensorflow         # Deep learning
scikit-learn       # ML utilities
plotly             # Interactive charts
ta                 # Technical analysis
phidata            # AI agent framework
openai             # LLM integration
duckduckgo-search  # Web search for agents
python-dotenv      # Environment management
```

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the `app/` directory:

```bash
# Required: OpenAI API Key for sentiment analysis
OPENAI_API_KEY=sk-proj-...

# Optional: Groq API Key (if switching back to Groq models)
# GROQ_API_KEY=gsk_...
```

### Model Configuration

Edit `app/services/forecasting.py` to adjust:

- `look_back`: Number of days for LSTM input (default: 60)
- `epochs`: Training epochs (default: 10)
- `batch_size`: Training batch size (default: 32)

### Agent Parameters

Edit `app/services/sentiment.py`:

- Model: `gpt-5-nano` (or `gpt-4`, `gpt-3.5-turbo`)
- Timeframe: 7-14 days (adjustable in prompts)

---

## 📁 Project Structure

```
new_commodities/
├── app/
│   ├── main.py                 # Streamlit entry point
│   ├── requirements.txt        # Python dependencies
│   ├── .env                    # Environment variables (not in git)
│   ├── Dockerfile              # Docker configuration
│   ├── services/
│   │   ├── market_data.py      # Data fetching + indicators
│   │   ├── forecasting.py      # Bi-LSTM model
│   │   └── sentiment.py        # AI agents
│   └── components/
│       └── charting.py         # Plotly visualizations
├── docker-compose.yml          # Docker orchestration
├── Makefile                    # Build automation
└── README.md                   # This file
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines

- Follow PEP 8 for Python code
- Add docstrings to all functions
- Update README for new features
- Test with multiple commodity tickers

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Yahoo Finance** for market data
- **OpenAI** for GPT models
- **phidata** for agent orchestration framework
- **Streamlit** for rapid UI development

---

## 📧 Support

For questions or support, contact: [joaovz2001@gmail.com](mailto:joaovz2001@gmail.com)

---

**Built with ❤️ for commodity traders worldwide**
