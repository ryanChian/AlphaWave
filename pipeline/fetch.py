# pipeline/fetch.py

import yfinance as yf
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_TICKERS, START_DATE, END_DATE, DATA_DIR, INTERVAL

def fetch_futures_data(tickers=ALL_TICKERS, start=START_DATE, end=END_DATE, interval=INTERVAL):
    """
    Downloads daily OHLCV data for all futures tickers from Yahoo Finance.
    Saves each ticker as its own CSV in data/raw/
    Combines all close prices into data/processed/close_prices.csv
    """
    raw_dir = os.path.join(DATA_DIR, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    processed_dir = os.path.join(DATA_DIR, "processed")
    os.makedirs(processed_dir, exist_ok=True)

    all_close = {}

    for ticker in tickers:
        print(f"Fetching {ticker}...")
        try:
            df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

            if df.empty:
                print(f"  WARNING: No data for {ticker}, skipping.")
                continue

            # Flatten multi-level columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Remove timezone info
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            # Save raw OHLCV
            df.to_csv(os.path.join(raw_dir, f"{ticker.replace('=', '_')}.csv"))

            # Store close price
            close_series = df["Close"]
            if isinstance(close_series, pd.DataFrame):
                close_series = close_series.iloc[:, 0]
            all_close[ticker] = close_series

            print(f"  OK: {len(df)} rows")

        except Exception as e:
            print(f"  ERROR: {ticker} failed — {e}")

    # Combine all close prices into one DataFrame
    close_df = pd.DataFrame(all_close)
    close_df.index = pd.to_datetime(close_df.index)
    close_df.sort_index(inplace=True)

    # Save combined close prices
    close_df.to_csv(os.path.join(processed_dir, "close_prices.csv"))
    print(f"\nDone. Saved {close_df.shape[1]} tickers, {close_df.shape[0]} rows.")

    return close_df


if __name__ == "__main__":
    df = fetch_futures_data()
    print(df.tail())