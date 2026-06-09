# backtest/engine.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, INITIAL_CAPITAL, ANNUALIZATION

def calculate_turnover(positions):
    """
    Turnover = how much the positions change day to day.
    High turnover = lots of trading = lots of costs.
    """
    daily_turnover = positions.diff().abs().sum(axis=1)
    return daily_turnover

def apply_costs(portfolio_returns, positions, slippage_bps=5):
    """
    Subtract trading costs from returns each day.
    Cost = turnover × slippage
    """
    turnover = calculate_turnover(positions)
    daily_cost = turnover * (slippage_bps / 10000)
    net_returns = portfolio_returns - daily_cost
    return net_returns, daily_cost

def run_backtest(close_df, use_vol_targeting=True):
    """
    Main backtest loop.
    
    1. Build positions
    2. Calculate daily portfolio returns
    3. Apply costs
    4. Track cumulative performance
    """
    from portfolio.sizing import build_positions
    from signals.trend import calculate_returns, calculate_trend_signal
    from signals.volatility import calculate_realized_volatility, calculate_position_sizes

    # --- Build positions ---
    if use_vol_targeting:
        print("Running: Volatility Targeted Strategy")
        positions, returns = build_positions(close_df)
    else:
        print("Running: Equal Weight Baseline")
        returns = close_df.pct_change()
        signal = calculate_trend_signal(close_df, lookback_days=21)
        # Equal size for every market, just +1 or -1
        positions = signal.copy()

    # --- Daily portfolio return ---
    # Use yesterday's positions × today's returns
    # (we decide positions at close, get next day's return)
    portfolio_returns = (positions.shift(1) * returns).sum(axis=1)

    # --- Apply costs ---
    net_returns, daily_costs = apply_costs(portfolio_returns, positions)

    # --- Cumulative performance ---
    cumulative = (1 + net_returns).cumprod()
    equity_curve = cumulative * INITIAL_CAPITAL

    # --- Pack results ---
    results = {
        "positions":          positions,
        "returns":            returns,
        "portfolio_returns":  portfolio_returns,
        "net_returns":        net_returns,
        "daily_costs":        daily_costs,
        "cumulative":         cumulative,
        "equity_curve":       equity_curve
    }

    return results


if __name__ == "__main__":
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Run vol targeted strategy
    results_vol = run_backtest(close_df, use_vol_targeting=True)

    # Run equal weight baseline
    results_eq = run_backtest(close_df, use_vol_targeting=False)

    # Print last 5 days
    print("\n--- Net Returns Vol Targeted (last 5 rows) ---")
    print(results_vol["net_returns"].tail())

    print("\n--- Net Returns Equal Weight (last 5 rows) ---")
    print(results_eq["net_returns"].tail())

    print("\n--- Equity Curve Vol Targeted (last 5 rows) ---")
    print(results_vol["equity_curve"].tail())