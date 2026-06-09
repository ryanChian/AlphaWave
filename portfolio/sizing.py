# portfolio/sizing.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, FUTURES_UNIVERSE, MAX_POSITION, MAX_CLASS_EXPOSURE, MAX_PORTFOLIO_VOL, TARGET_VOL, VOL_LOOKBACK, ANNUALIZATION

def normalize_positions(positions):
    """
    Scale down the overall portfolio if total exposure is too large.
    This keeps the portfolio from being over-leveraged.
    """
    # Total absolute exposure across all markets
    total_exposure = positions.abs().sum(axis=1)

    # If total exposure exceeds number of assets, scale it down
    max_exposure = len(positions.columns)
    scale = (total_exposure / max_exposure).clip(lower=1.0)

    # Divide each row by the scale factor
    normalized = positions.div(scale, axis=0)

    return normalized

def apply_class_limits(positions, futures_universe=FUTURES_UNIVERSE, max_class=MAX_CLASS_EXPOSURE):
    """
    Make sure no single asset class takes up more than max_class (40%)
    of the total portfolio exposure on any given day.
    """
    positions = positions.copy()

    for asset_class, tickers in futures_universe.items():
        # Only use tickers that are actually in our positions
        class_tickers = [t for t in tickers if t in positions.columns]

        # Total absolute exposure for this class each day
        class_exposure = positions[class_tickers].abs().sum(axis=1)

        # Total absolute exposure across whole portfolio each day
        total_exposure = positions.abs().sum(axis=1)

        # Where class exceeds limit, scale it down
        class_weight = class_exposure / total_exposure.replace(0, np.nan)
        scale = (class_weight / max_class).clip(lower=1.0)

        positions[class_tickers] = positions[class_tickers].div(scale, axis=0)

    return positions

def apply_portfolio_vol_limit(positions, returns, max_vol=MAX_PORTFOLIO_VOL):
    """
    If the overall portfolio volatility exceeds max_vol (15%),
    scale down all positions proportionally.
    """
    # Calculate portfolio return each day
    portfolio_returns = (positions.shift(1) * returns).sum(axis=1)

    # Rolling 21 day volatility of portfolio
    portfolio_vol = portfolio_returns.rolling(21).std() * np.sqrt(ANNUALIZATION)

    # Where vol exceeds limit, scale down
    scale = (portfolio_vol / max_vol).clip(lower=1.0)

    positions = positions.div(scale, axis=0)

    return positions

def build_positions(close_df):
    """
    Full position building pipeline:
    1. Calculate returns
    2. Calculate trend signal
    3. Calculate realized volatility
    4. Size positions
    5. Apply all risk controls
    """
    from signals.trend import calculate_returns, calculate_trend_signal
    from signals.volatility import calculate_realized_volatility, calculate_position_sizes

    print("Calculating returns...")
    returns = calculate_returns(close_df)

    print("Calculating trend signal (1M)...")
    signal = calculate_trend_signal(close_df, lookback_days=252)

    print("Calculating realized volatility...")
    realized_vol = calculate_realized_volatility(returns)

    print("Sizing positions...")
    positions = calculate_position_sizes(signal, realized_vol)

    print("Normalizing total exposure...")
    positions = normalize_positions(positions)

    print("Applying asset class limits...")
    positions = apply_class_limits(positions)

    print("Applying portfolio volatility limit...")
    positions = apply_portfolio_vol_limit(positions, returns)

    return positions, returns


if __name__ == "__main__":
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    positions, returns = build_positions(close_df)

    print("\n--- Final Positions (last 5 rows) ---")
    print(positions.tail())

    print("\n--- Position Range ---")
    print(f"Max position: {positions.max().max():.3f}")
    print(f"Min position: {positions.min().min():.3f}")
    print(f"Average absolute position: {positions.abs().mean().mean():.3f}")