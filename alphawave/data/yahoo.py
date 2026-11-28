"""Historical daily OHLCV from Yahoo Finance (needs the optional ``data`` extra: yfinance)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

DEFAULT_LOOKBACK_DAYS = 1825


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in out.columns]
    out.index = pd.to_datetime(out.index, utc=True)
    out.index.name = "date"
    out = out[["open", "high", "low", "close", "volume"]]
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_symbol(symbol: str, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> pd.DataFrame:
    """Split- and dividend-adjusted daily bars for ``symbol`` over the last ``lookback_days``."""
    import yfinance as yf  # optional dependency, imported lazily

    start = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date()
    df = yf.download(symbol, start=str(start), interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"{symbol}: Yahoo returned no data")
    return _flatten(df)
