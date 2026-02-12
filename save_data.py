import yfinance as yf
import pickle

ticker = "RELIANCE.NS"

print(f"Downloading data for {ticker}...")

data = yf.download(ticker, start="2015-01-01")

# Save as pickle
pickle.dump(data, open(f"{ticker}_data.pkl", "wb"))

print("Data saved successfully as PKL file!")
