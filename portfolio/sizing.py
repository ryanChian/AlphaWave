# portfolio/sizing.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, FUTURES_UNIVERSE, MAX_POSITION,
                    MAX_CLASS_EXPOSURE, MAX_PORTFOLIO_VOL,
                    ANNUALIZATION, REBALANCE_FREQ)

def normalize_positions(positions):
    """
    Scale down total exposure if portfolio is over-leveraged.
    """
    total_exposure = positions.abs().sum(axis=1)
    max_exposure   = len(positions.columns)
    scale          = (total_exposure / max_exposure).clip(lower=1.0)
    return positions.div(scale, axis=0)

def apply_class_limits(positions, futures_universe=FUTURES_UNIVERSE, max_class=MAX_CLASS_EXPOSURE):
    """
    No single asset class exceeds max_class (40%) of total exposure.
    """
    positions = positions.copy()
    for asset_class, tickers in futures_universe.items():
        class_tickers  = [t for t in tickers if t in positions.columns]
        class_exposure = positions[class_tickers].abs().sum(axis=1)
        total_exposure = positions.abs().sum(axis=1).replace(0, np.nan)
        class_weight   = class_exposure / total_exposure
        scale          = (class_weight / max_class).clip(lower=1.0)
        positions[class_tickers] = positions[class_tickers].div(scale, axis=0)
    return positions

def apply_portfolio_vol_limit(positions, returns, max_vol=MAX_PORTFOLIO_VOL):
    """
    If overall portfolio vol exceeds max_vol, scale everything down.
    """
    portfolio_returns = (positions.shift(1) * returns).sum(axis=1)
    portfolio_vol     = portfolio_returns.rolling(21).std() * np.sqrt(ANNUALIZATION)
    scale             = (portfolio_vol / max_vol).clip(lower=1.0)
    positions         = positions.div(scale, axis=0)
    return positions

def apply_rebalance_schedule(positions, freq=REBALANCE_FREQ):
    """
    Only update positions on rebalance dates.
    Hold positions in between — no unnecessary trading.
    """
    positions_rebalanced = positions.resample(freq).last()
    positions_rebalanced = positions_rebalanced.reindex(positions.index, method="ffill")
    return positions_rebalanced

def build_positions(close_df):
    """
    Full position pipeline:
    1. Momentum signal + vol targeting
    2. Z-Score overstretch filter
    3. Normalize exposure
    4. Apply class limits
    5. Apply portfolio vol limit
    6. Apply rebalance schedule
    """
    from signals.trend import volatility_sized_positions, calculate_returns
    from signals.zscore import overstretch_filter

    print("  Computing momentum signal...")
    positions, signal, vol = volatility_sized_positions(close_df)

    print("  Applying Z-Score overstretch filter...")
    positions, zscores = overstretch_filter(positions, close_df)

    print("  Applying adaptive ranking...")
    from signals.ranking import rank_scaled_positions
    positions, ranks = rank_scaled_positions(positions, close_df)
    
    print("  Normalizing exposure...")
    positions = normalize_positions(positions)

    print("  Applying class limits...")
    positions = apply_class_limits(positions)

    print("  Applying portfolio vol limit...")
    returns   = calculate_returns(close_df)
    positions = apply_portfolio_vol_limit(positions, returns)

    print("  Applying rebalance schedule...")
    positions = apply_rebalance_schedule(positions)

    return positions, returns


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    print("Building positions...")
    positions, returns = build_positions(close_df)

    print("\n--- Final Positions (last 5 rows) ---")
    print(positions.tail().round(3))

    print(f"\n--- Position Stats ---")
    print(f"Max position:          {positions.max().max():.3f}")
    print(f"Min position:          {positions.min().min():.3f}")
    print(f"Avg total exposure:    {positions.abs().sum(axis=1).mean():.3f}x")
    print(f"Avg positions active:  {(positions != 0).sum(axis=1).mean():.1f} markets")