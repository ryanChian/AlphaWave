"""Normalise and clean raw OHLCV frames."""

from __future__ import annotations

import pandas as pd


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """UTC date index, lower-case OHLCV columns, no nulls, duplicates or zero-volume bars."""
    out = df.copy()
    out.index = pd.to_datetime(out.index, utc=True)
    out.index.name = "date"
    out.columns = [str(c).lower() for c in out.columns]
    out = out[["open", "high", "low", "close", "volume"]].dropna()
    out = out[~out.index.duplicated(keep="last")]
    out = out[out["volume"] > 0]
    return out.sort_index()
