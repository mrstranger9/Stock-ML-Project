import yfinance as yf
import pandas as pd
import numpy as np
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# -----------------------------------
# List of Top 10 Indian Stocks
# -----------------------------------
stocks = [
    "RELIANCE.NS", "HDFCBANK.NS", "TCS.NS", "INFY.NS",
    "ICICIBANK.NS", "SBIN.NS", "BHARTIARTL.NS",
    "BAJFINANCE.NS", "HINDUNILVR.NS", "LT.NS"
]

for ticker in stocks:
    print(f"\nTraining model for {ticker}")

    # -----------------------------------
    # 1. Download Data
    # -----------------------------------
    data = yf.download(ticker, start="2015-01-01")

    if data.empty:
        print(f"⚠ No data for {ticker}")
        continue

    # -----------------------------------
    # 2. Feature Engineering
    # -----------------------------------
    data['Return'] = data['Close'].pct_change()
    data['MA20'] = data['Close'].rolling(20).mean()
    data['MA50'] = data['Close'].rolling(50).mean()
    data['Volatility'] = data['Return'].rolling(20).std()
    data['Volume_Change'] = data['Volume'].pct_change()

    # RSI Calculation (Safe Version)
    delta = data['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / (avg_loss + 1e-10)  # Prevent division by zero
    data['RSI'] = 100 - (100 / (1 + rs))

    # -----------------------------------
    # 3. Target Creation (Future 5-day return)
    # -----------------------------------
    data['Future_Return'] = data['Close'].shift(-5) / data['Close'] - 1

    data['Signal'] = np.where(
        data['Future_Return'] > 0.02, 1,
        np.where(data['Future_Return'] < -0.02, -1, 0)
    )

    # -----------------------------------
    # 4. Clean Missing & Infinite Values
    # -----------------------------------
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(inplace=True)

    if len(data) < 200:
        print(f"⚠ Not enough cleaned data for {ticker}")
        continue

    # -----------------------------------
    # 5. Select Features
    # -----------------------------------
    features = ['Return', 'MA20', 'MA50', 'Volatility', 'Volume_Change', 'RSI']

    X = data[features]
    y = data['Signal']

    # -----------------------------------
    # 6. Time Series Train-Test Split
    # -----------------------------------
    split = int(len(data) * 0.8)

    X_train = X[:split]
    X_test = X[split:]
    y_train = y[:split]
    y_test = y[split:]

    # -----------------------------------
    # 7. Scaling
    # -----------------------------------
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -----------------------------------
    # 8. Model Training
    # -----------------------------------
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    # -----------------------------------
    # 9. Evaluation
    # -----------------------------------
    predictions = model.predict(X_test_scaled)
    print(classification_report(y_test, predictions))

    # -----------------------------------
    # 10. Save Model + Scaler + Features
    # -----------------------------------
    pickle.dump(model, open(f"{ticker}_model.pkl", "wb"))
    pickle.dump(scaler, open(f"{ticker}_scaler.pkl", "wb"))
    pickle.dump(features, open(f"{ticker}_features.pkl", "wb"))

    print(f"✅ {ticker} model saved successfully!")

print("\n🎉 All models trained and saved!")
