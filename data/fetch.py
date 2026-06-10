"""fetch.py — historical pull from Yahoo Finance, per-symbol intervals.

BTC-USD: daily candles, 5 years (long history, patient cross strategy)
ETH-USD: 1-hour candles resampled to 4h, 730 days (yfinance caps hourly
         history at 730 days and has NO native 4h interval — we build it)

Pipeline: fetch.py → data/cache/{SYMBOL}.csv → clean.py → backtest
Run from repo root:  python3 -m data.fetch
"""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

import config

# interval, lookback_days, resample_to (None = keep as fetched)
FETCH_PLAN = {
    "BTC-USD": ("1d", 1825, None),
    "ETH-USD": ("1h", 729, "4h"),   # 729 not 730 — stay under Yahoo's cap
}


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower()
                  for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume"]]
    return df[~df.index.duplicated(keep="last")].sort_index()


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                 "close": "last", "volume": "sum"})
    return out.dropna(subset=["open", "high", "low", "close"])


def fetch_symbol(symbol: str) -> pd.DataFrame:
    interval, lookback, resample_to = FETCH_PLAN[symbol]
    start = (datetime.now(timezone.utc) - timedelta(days=lookback)).date()
    df = yf.download(symbol, start=str(start), interval=interval,
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"{symbol}: Yahoo returned no data (rate limit or "
                           "bad ticker). Refusing to write an empty file.")
    df = _flatten(df)
    if resample_to:
        df = _resample(df, resample_to)
    return df


def fetch_all() -> dict:
    os.makedirs(config.DATA_DIR, exist_ok=True)
    result = {}
    for symbol in config.SYMBOLS:
        interval, lookback, resample_to = FETCH_PLAN[symbol]
        label = resample_to or interval
        print(f"Fetching {symbol} ({label} candles, {lookback}d lookback)...")
        df = fetch_symbol(symbol)
        path = os.path.join(config.DATA_DIR, f"{symbol}{config.DATA_EXT}")
        df.to_csv(path)
        result[symbol] = df
        print(f"  {len(df)} candles → {path}  "
              f"({df.index[0].date()} → {df.index[-1].date()})")
    return result


if __name__ == "__main__":
    fetch_all()