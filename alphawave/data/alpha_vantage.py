"""Alpha Vantage daily fetcher, used by the live scanner (Yahoo blocks many cloud IPs).

The API key is read from the ALPHAVANTAGE_API_KEY environment variable (see .env.example).
"""

from __future__ import annotations

import os
import time

import pandas as pd

BASE_URL = "https://www.alphavantage.co/query"
REQUEST_TIMEOUT_S = 30
CRYPTO_SYMBOLS = {"ETH-USD": ("ETH", "USD"), "LINK-USD": ("LINK", "USD")}


def api_key() -> str:
    try:
        from dotenv import load_dotenv  # optional

        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ALPHAVANTAGE_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def _get(params: dict) -> dict:
    import requests  # optional dependency, imported lazily

    response = requests.get(BASE_URL, params={**params, "apikey": api_key()}, timeout=REQUEST_TIMEOUT_S)
    response.raise_for_status()
    return response.json()


def _to_frame(series: dict) -> pd.DataFrame:
    df = pd.DataFrame.from_dict(series, orient="index")
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    mapping = {}
    for col in df.columns:
        for field in ("open", "high", "low", "close", "volume"):
            if field in col.lower() and field not in mapping.values():
                mapping[col] = field
                break
    df = df.rename(columns=mapping)
    df = df.loc[:, ~df.columns.duplicated()]
    return df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def _fetch(symbol: str) -> pd.DataFrame:
    if symbol in CRYPTO_SYMBOLS:
        base, quote = CRYPTO_SYMBOLS[symbol]
        data = _get({"function": "DIGITAL_CURRENCY_DAILY", "symbol": base, "market": quote})
        key = "Time Series (Digital Currency Daily)"
    else:
        data = _get({"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact"})
        key = "Time Series (Daily)"
    if key not in data:
        reason = data.get("Note") or data.get("Information") or data.get("Error Message") or "unexpected response"
        raise RuntimeError(f"{symbol}: Alpha Vantage error: {reason}")
    return _to_frame(data[key])


def av_fetch(symbol: str, delay: float = 1.2) -> pd.DataFrame:
    """Fetch with a delay between calls (the free tier is rate limited)."""
    time.sleep(delay)
    return _fetch(symbol)
