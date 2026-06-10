# portfolio/risk_controls.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FUTURES_UNIVERSE, MAX_CLASS_EXPOSURE, MAX_PORTFOLIO_VOL, ANNUALIZATION

def apply_class_limits(positions, futures_universe=FUTURES_UNIVERSE, max_class=MAX_CLASS_EXPOSURE):
    """
    Makes sure no single asset class takes up more than max_class (40%)
    of total portfolio exposure on any given day.

    Example:
        If crypto (BTC + ETH) makes up 60% of total exposure
        → scale both down until crypto = 40%
        → everything else stays the same
    """
    positions = positions.copy()

    for asset_class, tickers in futures_universe.items():
        # Only use tickers actually in our positions
        class_tickers = [t for t in tickers if t in positions.columns]

        # Total absolute exposure for this class each day
        class_exposure = positions[class_tickers].abs().sum(axis=1)

        # Total absolute exposure across whole portfolio each day
        total_exposure = positions.abs().sum(axis=1).replace(0, np.nan)

        # What fraction of portfolio is this class
        class_weight = class_exposure / total_exposure

        # Where class exceeds limit scale it down
        scale = (class_weight / max_class).clip(lower=1.0)

        positions[class_tickers] = positions[class_tickers].div(scale, axis=0)

    return positions


def apply_portfolio_vol_limit(positions, close_df, max_vol=MAX_PORTFOLIO_VOL):
    """
    If the overall portfolio volatility exceeds max_vol (15% annualized)
    scale down ALL positions proportionally.

    This is the last line of defense — if everything is running hot
    we reduce all bets across the board.
    """
    # Daily returns for each market
    returns = close_df.pct_change()

    # Simulate portfolio returns using current positions
    portfolio_returns = (positions.shift(1) * returns).sum(axis=1)

    # Rolling 21 day portfolio volatility annualized
    portfolio_vol = portfolio_returns.rolling(21).std() * np.sqrt(ANNUALIZATION)

    # Where vol exceeds limit scale everything down
    scale = (portfolio_vol / max_vol).clip(lower=1.0)
    positions = positions.div(scale, axis=0)

    return positions, portfolio_vol


def apply_all_controls(positions, close_df):
    """
    Runs all risk controls in order:
    1. Asset class exposure limits
    2. Portfolio volatility cap
    """
    print("Applying class exposure limits...")
    positions = apply_class_limits(positions)

    print("Applying portfolio volatility cap...")
    positions, portfolio_vol = apply_portfolio_vol_limit(positions, close_df)

    return positions, portfolio_vol


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    from signals.zscore import compute_zscores, generate_signals
    from signals.volatility import realized_vol
    from portfolio.sizing import position_size

    zscores   = compute_zscores(close_df)
    signals   = generate_signals(zscores)
    positions = position_size(signals, close_df)

    print("\n--- Before Risk Controls ---")
    print(f"Max position: {positions.max().max():.3f}")
    print(f"Min position: {positions.min().min():.3f}")
    print(f"Avg total exposure: {positions.abs().sum(axis=1).mean():.3f}x")

    positions, portfolio_vol = apply_all_controls(positions, close_df)

    print("\n--- After Risk Controls ---")
    print(f"Max position: {positions.max().max():.3f}")
    print(f"Min position: {positions.min().min():.3f}")
    print(f"Avg total exposure: {positions.abs().sum(axis=1).mean():.3f}x")

    print("\n--- Portfolio Vol (last 5 rows) ---")
    print(portfolio_vol.tail())

    print("\n--- Final Positions (last 5 rows) ---")
    print(positions.tail().round(3))