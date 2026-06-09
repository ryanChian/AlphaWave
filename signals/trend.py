# signals/trend.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, LOOKBACK_WINDOWS

def calculate_returns(close_df):
    """
    Calculate daily returns for each ticker.
    Return = (today's price - yesterday's price) / yesterday's price
    """
    return close_df.pct_change()

def calculate_trend_signal(close_df, lookback_days):
    """
    For each market on each day, look back N days and ask:
    is the price higher or lower than it was N days ago?

    +1 = trending up (go long)
    -1 = trending down (go short)
    """
    # Return over the lookback window
    past_return = close_df.pct_change(periods=lookback_days)

    # Convert to signal: +1 or -1
    signal = np.sign(past_return)

    return signal

def calculate_all_signals(close_df):
    """
    Calculate trend signals for all lookback windows defined in config.
    Returns a dictionary of DataFrames, one per lookback window.
    """
    signals = {}

    for name, days in LOOKBACK_WINDOWS.items():
        print(f"Calculating {name} trend signal ({days} days)...")
        signals[name] = calculate_trend_signal(close_df, days)

    return signals

if __name__ == "__main__":
    # Load clean data
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Calculate daily returns
    returns = calculate_returns(close_df)

    # Calculate all trend signals
    signals = calculate_all_signals(close_df)

    # Print a sample
    print("\n--- 1 Month Trend Signals (last 5 rows) ---")
    print(signals["1M"].tail())

    print("\n--- Daily Returns (last 5 rows) ---")
    print(returns.tail())