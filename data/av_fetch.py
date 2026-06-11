"""av_fetch.py — Alpha Vantage data fetcher for cloud scanner.
Used ONLY by scanner.py on PythonAnywhere.
Local backtesting still uses fetch.py (Yahoo Finance).
"""
import time
import requests
import pandas as pd

AV_KEY = "I0C7NXV0V3FOOZC6"

CRYPTO_SYMBOLS = {
    "ETH-USD":  ("ETH",  "USD"),
    "LINK-USD": ("LINK", "USD"),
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
        raise RuntimeError(
            f"{symbol}: Alpha Vantage error — "
            f"{data.get('Note') or data.get('Information') or data}"
        )

    ts = data["Time Series (Daily)"]
    df = pd.DataFrame.from_dict(ts, orient="index")
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    df.columns = [c.split(". ")[-1].lower() for c in df.columns]
    df = df.rename(columns={"adjusted close": "adj_close"})
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df.sort_index()


def _fetch_crypto(symbol: str) -> pd.DataFrame:
    from_sym, to_sym = CRYPTO_SYMBOLS[symbol]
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
        raise RuntimeError(
            f"{symbol}: Alpha Vantage error — "
            f"{data.get('Note') or data.get('Information') or data}"
        )

    ts = data[key]
    df = pd.DataFrame.from_dict(ts, orient="index")
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"

    # Normalize column names — AV crypto columns vary by version
    col_map = {}
    for col in df.columns:
        low = col.lower()
        if "open" in low:
            col_map[col] = "open"
        elif "high" in low:
            col_map[col] = "high"
        elif "low" in low:
            col_map[col] = "low"
        elif "close" in low:
            col_map[col] = "close"
        elif "volume" in low:
            col_map[col] = "volume"
    df = df.rename(columns=col_map)

    # Keep only first occurrence of each column
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df.sort_index()


def av_fetch(symbol: str, delay: float = 1.2) -> pd.DataFrame:
    """Fetch with rate limit delay — AV free tier = 1 req/sec."""
    time.sleep(delay)
    if symbol in CRYPTO_SYMBOLS:
        return _fetch_crypto(symbol)
    return _fetch_equity(symbol)