# signals/zscore.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ZSCORE_LOOKBACK, ZSCORE_THRESHOLD, POSITION_REDUCE, VOL_LOOKBACK

def compute_zscores(close_df, lookback=ZSCORE_LOOKBACK, vol_lookback=VOL_LOOKBACK):
    """
    5-day Z-Score for each market.
    Measures how extreme the recent move is relative to normal volatility.

    Z-Score = 5-day return / (21-day daily vol x sqrt(5))
    """
    five_day_return = close_df.pct_change(periods=lookback)
    daily_returns   = close_df.pct_change()
    daily_std       = daily_returns.rolling(window=vol_lookback).std()
    weekly_vol      = daily_std * np.sqrt(lookback)

    zscore = five_day_return / weekly_vol
    return zscore


def overstretch_filter(positions, close_df, threshold=ZSCORE_THRESHOLD, reduce=POSITION_REDUCE):
    """
    Reduces position size when market is statistically overstretched.

    Rules:
    - Long position + Z-Score > +threshold  → market ran up too far → reduce long
    - Short position + Z-Score < -threshold → market dropped too far → reduce short

    This prevents adding full momentum exposure into an already stretched move.
    Does NOT flip the direction — just reduces size.
    """
    zscores  = compute_zscores(close_df)
    filtered = positions.copy()

    # Long positions that are overstretched to upside
    long_overstretched  = (positions > 0) & (zscores >  threshold)

    # Short positions that are overstretched to downside
    short_overstretched = (positions < 0) & (zscores < -threshold)

    # Reduce size by POSITION_REDUCE factor (default 50%)
    filtered[long_overstretched]  *= reduce
    filtered[short_overstretched] *= reduce

    return filtered, zscores


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    from signals.trend import volatility_sized_positions
    positions, signal, vol = volatility_sized_positions(close_df)

    filtered, zscores = overstretch_filter(positions, close_df)

    print("--- Z-Scores (last 5 rows) ---")
    print(zscores.tail().round(2))

    print("\n--- Positions Before Filter (last 5 rows) ---")
    print(positions.tail().round(3))

    print("\n--- Positions After Filter (last 5 rows) ---")
    print(filtered.tail().round(3))

    print("\n--- How many positions were reduced today ---")
    today_before = positions.iloc[-1]
    today_after  = filtered.iloc[-1]
    reduced = (today_before != today_after).sum()
    print(f"  {reduced} out of {len(today_before)} markets had positions reduced")