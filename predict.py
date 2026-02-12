import yfinance as yf
import pandas as pd
import numpy as np
import pickle

ticker = "RELIANCE.NS"

# Load saved files
model = pickle.load(open(f"{ticker}_model.pkl", "rb"))
scaler = pickle.load(open(f"{ticker}_scaler.pkl", "rb"))
features = pickle.load(open(f"{ticker}_features.pkl", "rb"))

# Download latest data
data = yf.download(ticker, period="3mo")

# Feature Engineering (same as training)
data['Return'] = data['Close'].pct_change()
data['MA20'] = data['Close'].rolling(20).mean()
data['MA50'] = data['Close'].rolling(50).mean()
data['Volatility'] = data['Return'].rolling(20).std()
data['Volume_Change'] = data['Volume'].pct_change()

delta = data['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
data['RSI'] = 100 - (100 / (1 + rs))

data = data.dropna()

latest = data.iloc[-1]

X = pd.DataFrame([latest[features]])

X_scaled = scaler.transform(X)

prediction = model.predict(X_scaled)

if prediction[0] == 1:
    print("📈 Model Prediction: BUY Signal")
elif prediction[0] == -1:
    print("📉 Model Prediction: SELL Signal")
else:
    print("➖ Model Prediction: HOLD")
