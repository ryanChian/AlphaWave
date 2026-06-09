# signals/volatility.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, VOL_LOOKBACK, ANNUALIZATION

def calculate_realized_volatility(returns, lookback=VOL_LOOKBACK):
    """
    For each market on each day, calculate how volatile it has been
    over the past N days.

    Realized Vol = standard deviation of daily returns × sqrt(252)
    This converts daily volatility to annualized volatility.
    """
    realized_vol = returns.rolling(window=lookback).std() * np.sqrt(ANNUALIZATION)
    return realized_vol

def calculate_position_sizes(signal, realized_vol, target_vol=0.10, max_position=2.0):
    """
    Size each position based on the trend signal and volatility.

    Position Size = Trend Signal × (Target Vol / Realized Vol)

    - High vol market → smaller position
    - Low vol market → larger position
    - Capped at max_position to avoid too much leverage
    """
    # Avoid division by zero
    realized_vol = realized_vol.replace(0, np.nan)

    # Core formula
    position = signal * (target_vol / realized_vol)

    # Cap position size
    position = position.clip(-max_position, max_position)

    return position


if __name__ == "__main__":
    from signals.trend import calculate_returns, calculate_trend_signal

    # Load clean data
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Calculate returns
    returns = calculate_returns(close_df)

    # Calculate 1M trend signal
    signal = calculate_trend_signal(close_df, lookback_days=21)

    # Calculate realized volatility
    realized_vol = calculate_realized_volatility(returns)

    # Calculate position sizes
    positions = calculate_position_sizes(signal, realized_vol)

    print("--- Realized Volatility (last 5 rows) ---")
    print(realized_vol.tail())

    print("\n--- Position Sizes (last 5 rows) ---")
    print(positions.tail())