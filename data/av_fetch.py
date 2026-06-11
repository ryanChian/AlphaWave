"""av_fetch.py — Alpha Vantage data fetcher for cloud scanner.
Used ONLY by scanner.py on PythonAnywhere.
Local backtesting still uses fetch.py (Yahoo Finance).
"""
import requests
import pandas as pd
from datetime import datetime, timezone

AV_KEY = "I0C7NXV0V3FOOZC6"

# Alpha Vantage uses different symbols for crypto
SYMBOL_MAP = {
    "ETH-USD":  ("DIGITAL_CURRENCY_DAILY", "ETH", "USD"),
    "LINK-USD": ("DIGITAL_CURRENCY_DAILY", "LINK", "USD"),
}

def _fetch_equity(symbol: str) -> pd.DataFrame:
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY_ADJUSTED"
        f"&symbol={symbol}"
        f"&outputsize=compact"
        f"&apikey={AV_KEY}"
    )
    r = requests.get(url, timeout=30)
    data = r.json()

    if "Time Series (Daily)" not in data:
        raise RuntimeError(f"{symbol}: Alpha Vantage error — {data.get('Note') or data.get('Information') or data}")

    ts = data["Time Series (Daily)"]
    df = pd.DataFrame.from_dict(ts, orient="index")
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    df = df.rename(columns={
        "1. open":             "open",
        "2. high":             "high",
        "3. low":              "low",
        "4. close":            "close",
        "5. adjusted close":   "adj_close",
        "6. volume":           "volume",
    })
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df.sort_index()
    return df


def _fetch_crypto(symbol: str) -> pd.DataFrame:
    _, from_sym, to_sym = SYMBOL_MAP[symbol]
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=DIGITAL_CURRENCY_DAILY"
        f"&symbol={from_sym}"
        f"&market={to_sym}"
        f"&apikey={AV_KEY}"
    )
    r = requests.get(url, timeout=30)
    data = r.json()

    key = "Time Series (Digital Currency Daily)"
    if key not in data:
        raise RuntimeError(f"{symbol}: Alpha Vantage error — {data.get('Note') or data.get('Information') or data}")

    ts = data[key]
    df = pd.DataFrame.from_dict(ts, orient="index")
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    df = df.rename(columns={
        f"1a. open ({to_sym})":   "open",
        f"2a. high ({to_sym})":   "high",
        f"3a. low ({to_sym})":    "low",
        f"4a. close ({to_sym})":  "close",
        f"5. volume":              "volume",
    })
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df.sort_index()
    return df


def av_fetch(symbol: str) -> pd.DataFrame:
    if symbol in SYMBOL_MAP:
        return _fetch_crypto(symbol)
    else:
        return _fetch_equity(symbol)