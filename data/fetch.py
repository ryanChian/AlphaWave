"""fetch.py — one-time historical pull from Yahoo Finance.

Pipeline: fetch.py → data/cache/{SYMBOL}.csv → clean.py → backtest.py
Symbols are Yahoo tickers (config.SYMBOLS, e.g. "BTC-USD") end to end —
one naming scheme, no mapping layer. Filenames match exactly what
backtest.load_csv() looks for.
"""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

import config


def fetch_ohlcv(ticker: str, lookback_days: int = config.LOOKBACK_DAYS) -> pd.DataFrame:
    # yfinance `period` only accepts fixed tokens (1y, 5y, max...) — an
    # arbitrary "1825d" raises. Use an explicit start date instead.
    start = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date()
    df = yf.download(ticker, start=str(start), interval="1d",
                     auto_adjust=True, progress=False)

    if df is None or df.empty:
        raise RuntimeError(
            f"{ticker}: Yahoo returned no data (bad ticker or rate limit). "
            "Refusing to write an empty file.")

    # Recent yfinance returns MultiIndex columns even for one ticker
    df.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower()
                  for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"

    df = df[["open", "high", "low", "close", "volume"]]
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if len(df) < lookback_days * 0.9:
        print(f"  WARNING: asked for ~{lookback_days} candles, got {len(df)}. "
              "Yahoo's history may be capped for this ticker — check before trusting.")
    return df


def fetch_all() -> dict[str, pd.DataFrame]:
    os.makedirs(config.DATA_DIR, exist_ok=True)
    result = {}
    for symbol in config.SYMBOLS:
        print(f"Fetching {symbol}...")
        df = fetch_ohlcv(symbol)
        path = os.path.join(config.DATA_DIR, f"{symbol}{config.DATA_EXT}")
        df.to_csv(path)
        result[symbol] = df
        print(f"  {len(df)} candles → {path}  "
              f"({df.index[0].date()} → {df.index[-1].date()})")
    return result


if __name__ == "__main__":
    fetch_all()