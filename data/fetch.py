"""fetch.py — historical pull from Yahoo Finance.

Pipeline: fetch.py → data/cache/{SYMBOL}.csv → clean.py → backtest
Run from repo root: python -m data.fetch
"""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

import config

FETCH_PLAN = {
    "ETH-USD":  ("1d", 1825, None),
    "LINK-USD": ("1d", 1825, None),
    "QQQ":      ("1d", 1825, None),
    "IWM":      ("1d", 1825, None),
    "COIN":     ("1d", 1825, None),
    "NVDA":     ("1d", 1825, None),
    "EEM":      ("1d", 1825, None),
    "SMH":      ("1d", 1825, None),
    "APP":      ("1d", 1825, None),
    "AMAT":     ("1d", 1825, None),
    "CVNA":     ("1d", 1825, None),
    "CELH":     ("1d", 1825, None),
    "AMZN":     ("1d", 1825, None),
    "TMDX":     ("1d", 1825, None),
    "PODD":     ("1d", 1825, None),
    "RUN":      ("1d", 1825, None),
    "LMT":      ("1d", 1825, None),
    "GE":       ("1d", 1825, None),
    "CAT":      ("1d", 1825, None),
    "WMT":      ("1d", 1825, None),
    "GS":       ("1d", 1825, None),
    "MS":       ("1d", 1825, None),
    "AXP":      ("1d", 1825, None),
    "MCO":      ("1d", 1825, None),
}


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower()
                  for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume"]]
    return df[~df.index.duplicated(keep="last")].sort_index()


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule).agg({"open": "first", "high": "max",
                                  "low": "min", "close": "last",
                                  "volume": "sum"})
    return out.dropna(subset=["open", "high", "low", "close"])


def fetch_symbol(symbol: str) -> pd.DataFrame:
    interval, lookback, resample_to = FETCH_PLAN[symbol]
    start = (datetime.now(timezone.utc) - timedelta(days=lookback)).date()
    df = yf.download(symbol, start=str(start), interval=interval,
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"{symbol}: Yahoo returned no data.")
    df = _flatten(df)
    if resample_to:
        df = _resample(df, resample_to)
    return df


def fetch_all() -> dict:
    os.makedirs(config.DATA_DIR, exist_ok=True)
    result = {}
    for symbol in FETCH_PLAN:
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