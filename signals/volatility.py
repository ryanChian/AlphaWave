# signals/volatility.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VOL_LOOKBACK, ANNUALIZATION

def realized_vol(close_df, lookback=VOL_LOOKBACK):
    """
    Calculates annualized realized volatility for each market.
    
    Steps:
    1. Calculate daily returns
    2. Rolling standard deviation over lookback window
    3. Annualize by multiplying by sqrt(252)
    
    Returns DataFrame same shape as close_df.
    """
    daily_returns = close_df.pct_change()
    vol = daily_returns.rolling(window=lookback).std() * np.sqrt(ANNUALIZATION)
    return vol


def daily_vol(close_df, lookback=VOL_LOOKBACK):
    """
    Same as realized_vol but NOT annualized.
    Used specifically for stop loss calculation.
    
    Stop loss needs daily vol, not annual vol.
    """
    daily_returns = close_df.pct_change()
    vol = daily_returns.rolling(window=lookback).std()
    return vol


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    ann_vol = realized_vol(close_df)
    day_vol = daily_vol(close_df)

    print("--- Annualized Realized Volatility (last 5 rows) ---")
    print(ann_vol.tail())

    print("\n--- Daily Volatility (last 5 rows) ---")
    print(day_vol.tail())

    print("\n--- Vol Summary (most recent day) ---")
    latest = ann_vol.iloc[-1].sort_values(ascending=False)
    for ticker, vol in latest.items():
        print(f"  {ticker:<8} {vol*100:.1f}%")