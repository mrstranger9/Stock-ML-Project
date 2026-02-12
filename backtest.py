import yfinance as yf
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# -----------------------------------
# Select Stock
# -----------------------------------
ticker = "RELIANCE.NS"

print(f"\nRunning Backtest for {ticker}")

# -----------------------------------
# Load Saved Model Files
# -----------------------------------
model = pickle.load(open(f"{ticker}_model.pkl", "rb"))
scaler = pickle.load(open(f"{ticker}_scaler.pkl", "rb"))
features = pickle.load(open(f"{ticker}_features.pkl", "rb"))

# -----------------------------------
# Download Historical Data
# -----------------------------------
data = yf.download(ticker, start="2018-01-01")

# -----------------------------------
# Feature Engineering (MUST MATCH TRAINING)
# -----------------------------------
data['Return'] = data['Close'].pct_change()
data['MA20'] = data['Close'].rolling(20).mean()
data['MA50'] = data['Close'].rolling(50).mean()
data['Volatility'] = data['Return'].rolling(20).std()
data['Volume_Change'] = data['Volume'].pct_change()

# RSI (Safe Version)
delta = data['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / (avg_loss + 1e-10)
data['RSI'] = 100 - (100 / (1 + rs))

# Clean Data
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data.dropna(inplace=True)

# -----------------------------------
# Make Predictions
# -----------------------------------
X = data[features]
X_scaled = scaler.transform(X)

data['Prediction'] = model.predict(X_scaled)

# -----------------------------------
# Strategy Returns (Shift to avoid lookahead bias)
# -----------------------------------
data['Strategy_Return'] = data['Prediction'].shift(1) * data['Return']

# -----------------------------------
# Cumulative Performance
# -----------------------------------
data['Cumulative_Strategy'] = (1 + data['Strategy_Return']).cumprod()
data['Cumulative_Market'] = (1 + data['Return']).cumprod()

# -----------------------------------
# Plot Results
# -----------------------------------
plt.figure(figsize=(12,6))
plt.plot(data['Cumulative_Strategy'], label="ML Strategy")
plt.plot(data['Cumulative_Market'], label="Buy & Hold")
plt.legend()
plt.title(f"Backtest Performance for {ticker}")
plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.show()

print("\nBacktest Completed Successfully!")
