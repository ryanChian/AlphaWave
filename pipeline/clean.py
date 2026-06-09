# pipeline/clean.py

import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR

def clean_close_prices():
    """
    Loads the combined close prices, handles missing data,
    and saves a cleaned version to data/processed/close_prices_clean.csv
    """
    # Load combined close prices
    path = os.path.join(DATA_DIR, "processed", "close_prices.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} tickers")
    print(f"\nMissing values per ticker:")
    print(df.isnull().sum())

    # Step 1: Keep only rows where at least 80% of tickers have data
    min_tickers = int(df.shape[1] * 0.8)
    df = df.dropna(thresh=min_tickers)
    print(f"\nAfter dropping sparse rows: {df.shape[0]} rows")

    # Step 2: Forward fill remaining gaps (carry last known price forward)
    df = df.ffill()

    # Step 3: Drop any remaining NaNs (start of series before ticker existed)
    df = df.dropna()
    print(f"After forward fill and dropna: {df.shape[0]} rows")

    # Step 4: Remove duplicate dates if any
    df = df[~df.index.duplicated(keep="first")]

    # Step 5: Make sure index is sorted
    df = df.sort_index()

    # Save cleaned file
    out_path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    df.to_csv(out_path)
    print(f"\nSaved clean data: {df.shape[0]} rows x {df.shape[1]} tickers")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")

    return df


if __name__ == "__main__":
    df = clean_close_prices()
    print(df.tail())