# portfolio/sizing.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TARGET_VOL, MAX_POSITION, DATA_DIR
from signals.volatility import realized_vol

def position_size(signals_df, close_df):
    """
    Calculates volatility-adjusted position size for each market each day.

    Formula:
        Position Size = Signal x (Target Vol / Realized Vol)

    - Signal is +1 (buy) or -1 (sell) or 0 (no trade)
    - Target Vol is 10% annualized (set in config)
    - Realized Vol is how much this market has actually been moving
    - Position capped at MAX_POSITION (2.0x)

    Returns DataFrame same shape as signals_df.
    """
    # Calculate annualized realized vol for each market
    vol = realized_vol(close_df)

    # Avoid division by zero
    vol = vol.replace(0, np.nan)

    # Core formula
    raw_position = signals_df * (TARGET_VOL / vol)

    # Cap at max position
    positions = raw_position.clip(-MAX_POSITION, MAX_POSITION)

    return positions


def position_summary(positions_df):
    """
    Prints a summary of position sizes across the basket.
    """
    print("\n--- Position Size Summary (last 5 rows) ---")
    print(positions_df.tail().round(3))

    print("\n--- Average Absolute Position Per Market ---")
    avg = positions_df.abs().mean().sort_values(ascending=False)
    for ticker, size in avg.items():
        print(f"  {ticker:<8} avg position: {size:.3f}x")

    print(f"\n--- Average Total Portfolio Exposure ---")
    total = positions_df.abs().sum(axis=1).mean()
    print(f"  {total:.2f}x across all markets")


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    from signals.zscore import compute_zscores, generate_signals
    zscores  = compute_zscores(close_df)
    signals  = generate_signals(zscores)
    positions = position_size(signals, close_df)

    position_summary(positions)