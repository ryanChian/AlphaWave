# signals/zscore.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ZSCORE_LOOKBACK, VOL_LOOKBACK, ZSCORE_ENTRY, ZSCORE_EXIT, ANNUALIZATION
from signals.volatility import realized_vol

def compute_zscores(close_df, lookback=ZSCORE_LOOKBACK, vol_lookback=VOL_LOOKBACK):
    """
    For each market on each day, calculates how extreme the
    5-day price move is relative to that market's own volatility.

    Steps:
    1. Calculate 5-day return for each market
    2. Calculate monthly volatility (daily vol x sqrt(21))
    3. Z-Score = 5-day return / monthly vol

    Returns DataFrame same shape as close_df.
    """
    # Step 1: 5-day return
    five_day_return = close_df.pct_change(periods=lookback)

    # Step 2: monthly vol — convert daily vol to monthly
    daily_returns = close_df.pct_change()
    daily_std = daily_returns.rolling(window=vol_lookback).std()
    monthly_vol = daily_std * np.sqrt(5)

    # Step 3: Z-Score
    zscore = five_day_return / monthly_vol

    return zscore


def generate_signals(zscore_df, entry=ZSCORE_ENTRY, exit=ZSCORE_EXIT):
    """
    Converts Z-Scores into trade signals.

    Returns a DataFrame of signals:
        +1  = buy signal (market oversold, expect reversion up)
        -1  = sell signal (market overbought, expect reversion down)
         0  = no signal
    """
    signals = pd.DataFrame(0, index=zscore_df.index, columns=zscore_df.columns)

    # Buy when Z-Score drops below -entry threshold
    signals[zscore_df < -entry] = 1

    # Sell when Z-Score rises above +entry threshold
    signals[zscore_df > entry] = -1

    return signals


def signal_summary(zscore_df, signals_df):
    """
    Prints a summary of how often signals fire for each market.
    Useful for checking if thresholds are too tight or too loose.
    """
    print("\n--- Signal Frequency (% of days with active signal) ---")
    total_days = len(signals_df)
    for ticker in signals_df.columns:
        buys  = (signals_df[ticker] == 1).sum()
        sells = (signals_df[ticker] == -1).sum()
        total = buys + sells
        pct   = total / total_days * 100
        print(f"  {ticker:<8}  Buy: {buys:>4}  Sell: {sells:>4}  Total: {total:>4}  ({pct:.1f}% of days)")


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Calculate Z-Scores
    zscores = compute_zscores(close_df)

    # Generate signals
    signals = generate_signals(zscores)

    print("--- Z-Scores (last 5 rows) ---")
    print(zscores.tail().round(2))

    print("\n--- Signals (last 5 rows) ---")
    print(signals.tail())

    # Signal frequency summary
    signal_summary(zscores, signals)

    print("\n--- Most Recent Z-Scores ---")
    latest = zscores.iloc[-1].sort_values()
    for ticker, z in latest.items():
        arrow = "BUY  <--" if z < -ZSCORE_ENTRY else "SELL <--" if z > ZSCORE_ENTRY else ""
        print(f"  {ticker:<8} Z: {z:>6.2f}  {arrow}")