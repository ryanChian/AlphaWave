"""clean.py — validates and cleans raw OHLCV CSVs produced by fetch.py.

Reads:  data/cache/{symbol}.csv
Writes: same file in-place (clean replaces raw)
"""
import os
import glob
import pandas as pd
import config


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize index
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "date"

    # Normalize column names
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]

    # Drop nulls, dupes, zero-volume
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df["volume"] > 0]
    df = df.sort_index()

    return df


def clean_all() -> None:
    for symbol in config.SYMBOLS:
        path = os.path.join(config.DATA_DIR, f"{symbol}{config.DATA_EXT}")
        if not os.path.exists(path):
            print(f"MISSING: {path} — run fetch.py first")
            continue
        raw = pd.read_csv(path, index_col=0, parse_dates=True)
        before = len(raw)
        cleaned = clean(raw)
        after = len(cleaned)
        cleaned.to_csv(path)
        print(f"{symbol}: {before} → {after} rows  "
              f"(dropped {before - after})  [{cleaned.index[0].date()} → {cleaned.index[-1].date()}]")


if __name__ == "__main__":
    clean_all()