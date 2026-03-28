# HDFC Sensex Machine Learning Trading Pipeline

This repository contains a full pipeline for fetching historical stock data, calculating technical indicators, defining market regimes/labels, and training a K-Nearest Neighbors (KNN) classification model for trading signals.

## Project Files

- **`data.py`**: Connects to the Upstox API to fetch 1-minute historical candlestick data for the index "Nifty 50". Handles authentication, fetches data over a 3-year period in chunks, cleans the dataset, and resamples it into 5-minute, 15-minute, and 1-hour continuous intervals.
- **`add_indicators.py`**: Reads the resampled data and calculates key technical indicators across the different timeframes: Exponential Moving Averages (EMA 9, 21, 50), Relative Strength Index (RSI 14), and Average True Range (ATR 14).
- **`label_data.py`**: Synthesizes multi-timeframe indicator data to assign trading regime labels. It maps 1-hour trend alignment (regime scores) with 15-minute EMA alignment, ATR volatility conditions, and RSI thresholds to classify the market state into 4 categories:
  - `1`: TRENDING_UP
  - `-1`: TRENDING_DOWN
  - `2`: RANGING
  - `0`: UNCLEAR
- **`knn_train.py`**: Trains a K-Nearest Neighbors (KNN) classifier using generated features (like `rsi_14_15m`, `atr_pct`, `ema_dist_pct`, `regime_score`) to predict the market regime. Implements RobustScaling, TimeSeries cross-validation for hyperparameter tuning, and class balancing. Saves the model components to use later for live trading or backtesting.

## Usage Workflow

1. **Fetch Data:** Run `python data.py`. Follow the console prompt to authenticate with Upstox API in the browser and paste the returned redirect code.
2. **Add Indicators:** Run `python add_indicators.py` to extract technical analysis data.
3. **Label Dataset:** Run `python label_data.py` to classify data points into deterministic trading regimes.
4. **Train Model:** Run `python knn_train.py` to train the classification model. Model artifacts (`knn_model.pkl`, `scaler.pkl`) will be output to the local artifacts folder.

## Environment Requirements

- `pandas`
- `numpy`
- `requests`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `joblib`
