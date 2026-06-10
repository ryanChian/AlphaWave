# pipeline/clean.py

import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR

def clean_close_prices():
    """
    Loads combined close prices, handles missing data,
    saves cleaned version to data/processed/close_prices_clean.csv
    """
    path = os.path.join(DATA_DIR, "processed", "close_prices.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} tickers")
    print(f"\nMissing values per ticker:")
    print(df.isnull().sum())

    # Step 1: Drop today if market hasn't closed yet
    df = df.dropna(how="all")

    # Step 2: Keep only rows where at least 80% of tickers have data
    min_tickers = int(df.shape[1] * 0.8)
    df = df.dropna(thresh=min_tickers)

    # Step 3: Forward fill remaining gaps
    df = df.ffill()

    # Step 4: Drop any remaining NaNs at start of series
    df = df.dropna()

    # Step 5: Remove duplicate dates
    df = df[~df.index.duplicated(keep="first")]

    # Step 6: Sort oldest to newest
    df = df.sort_index()

    out_path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    df.to_csv(out_path)

    print(f"\nAfter cleaning: {df.shape[0]} rows x {df.shape[1]} tickers")
    print(f"Date range: {df.index[0].date()} to {df.index[-1].date()}")
    print(df.tail())

    return df


if __name__ == "__main__":
    df = clean_close_prices()