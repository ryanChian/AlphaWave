"""Load cached OHLCV CSVs into tidy frames."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

OHLCV = ("open", "high", "low", "close", "volume")
MIN_ROWS = 120


class DataError(ValueError):
    """Raised when a data file is missing, malformed or too short."""


def load_ohlcv_csv(path: Path | str, min_rows: int = MIN_ROWS) -> pd.DataFrame:
    """Read one OHLCV CSV, normalise columns, index by tz-naive date, drop duplicates."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"{path} not found. Run scripts/fetch_data.py first.")
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    date_col = next((c for c in ("date", "datetime", "timestamp", "time") if c in df.columns), None)
    if date_col is None:
        raise DataError(f"{path}: no date column in {list(df.columns)}")
    dates = pd.to_datetime(df[date_col], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    df = df.assign(date=dates).dropna(subset=["date"]).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    missing = set(OHLCV) - set(df.columns)
    if missing:
        raise DataError(f"{path}: missing columns {sorted(missing)}")
    df = df[list(OHLCV)].astype(float)
    if df[["open", "high", "low", "close"]].isna().any().any():
        raise DataError(f"{path}: NaNs in OHLC")
    if (df["close"] <= 0).any():
        raise DataError(f"{path}: non-positive close prices")
    if len(df) < min_rows:
        raise DataError(f"{path}: only {len(df)} rows, need {min_rows}")
    return df


def load_ohlcv_universe(symbols: Sequence[str], data_dir: Path | str) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    return {s: load_ohlcv_csv(data_dir / f"{s}.csv") for s in symbols}


def close_panel(frames: dict[str, pd.DataFrame], calendar_symbol: str | None = None) -> pd.DataFrame:
    """Wide close prices. With ``calendar_symbol`` every asset is sampled on that asset's
    trading days, so 7-day crypto series line up with the 5-day equity calendar."""
    wide = pd.DataFrame({s: f["close"] for s, f in frames.items()}).sort_index()
    if calendar_symbol is not None:
        wide = wide.loc[frames[calendar_symbol].index.intersection(wide.index)]
    return wide
