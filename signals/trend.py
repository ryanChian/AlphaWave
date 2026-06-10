# signals/trend.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MOMENTUM_LOOKBACK, VOL_LOOKBACK, ANNUALIZATION, TARGET_VOL, MAX_POSITION

def calculate_returns(close_df):
    """Daily returns for each market."""
    return close_df.pct_change()

def momentum_signal(close_df, lookback=MOMENTUM_LOOKBACK):
    """
    12 month momentum signal.
    +1 if price today is higher than 252 days ago
    -1 if price today is lower than 252 days ago
    """
    past_return = close_df.pct_change(periods=lookback)
    signal = np.sign(past_return)
    return signal

def realized_volatility(close_df, lookback=VOL_LOOKBACK):
    """
    Annualized realized volatility.
    Rolling 21-day std of daily returns x sqrt(252)
    """
    returns = calculate_returns(close_df)
    vol = returns.rolling(window=lookback).std() * np.sqrt(ANNUALIZATION)
    return vol

def volatility_sized_positions(close_df, lookback=MOMENTUM_LOOKBACK):
    """
    Combines momentum signal with volatility targeting.
    Position = Signal x (Target Vol / Realized Vol)
    Capped at MAX_POSITION.
    """
    signal = momentum_signal(close_df, lookback)
    vol    = realized_volatility(close_df)

    # Avoid division by zero
    vol = vol.replace(0, np.nan)

    # Core formula
    position = signal * (TARGET_VOL / vol)

    # Cap
    position = position.clip(-MAX_POSITION, MAX_POSITION)

    return position, signal, vol


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    positions, signal, vol = volatility_sized_positions(close_df)

    print("--- Momentum Signal (last 5 rows) ---")
    print(signal.tail())

    print("\n--- Volatility Sized Positions (last 5 rows) ---")
    print(positions.tail().round(3))

    print("\n--- Vol Summary (most recent) ---")
    latest_vol = vol.iloc[-1].sort_values(ascending=False)
    for ticker, v in latest_vol.items():
        print(f"  {ticker:<8} {v*100:.1f}%")