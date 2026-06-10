# backtest/costs.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SLIPPAGE_BPS, COMMISSION_PER_CONTRACT, INITIAL_CAPITAL

def trade_cost(notional, n_contracts=1):
    """
    Cost of a single trade.
    Used by the engine when a position opens or closes.

    notional    = dollar value of the trade
    n_contracts = number of contracts (default 1)
    """
    slippage   = notional * (SLIPPAGE_BPS / 10000)
    commission = n_contracts * COMMISSION_PER_CONTRACT
    return slippage + commission


def daily_portfolio_costs(positions, close_df):
    """
    Total trading costs for the whole portfolio each day.

    Costs only happen when positions CHANGE.
    Holding a position costs nothing — only entering or exiting does.

    Position is already expressed as fraction of capital:
        0.5 position on $100k = $50k notional
    So notional = position_change x INITIAL_CAPITAL
    """
    # How much did each position change day to day
    position_changes = positions.diff().abs()

    # Dollar value of each change
    notional_changes = position_changes * INITIAL_CAPITAL

    # Slippage on each change
    slippage_costs = notional_changes * (SLIPPAGE_BPS / 10000)

    # Commission per contract per market that changed
    commission_costs = (position_changes > 0).astype(int) * COMMISSION_PER_CONTRACT

    # Total cost per day across all markets
    total_daily_costs = (slippage_costs + commission_costs).sum(axis=1)

    return total_daily_costs


def cost_summary(daily_costs, n_years=5):
    """
    Prints a summary of trading costs.
    """
    total  = daily_costs.sum()
    annual = total / n_years
    per_day = daily_costs.mean()

    print("\n--- Cost Summary ---")
    print(f"  Total costs:        ${total:,.0f}")
    print(f"  Annual costs:       ${annual:,.0f}")
    print(f"  Avg cost per day:   ${per_day:,.2f}")
    print(f"  Cost as % capital:  {total/INITIAL_CAPITAL*100:.1f}%")


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    from signals.zscore import compute_zscores, generate_signals
    from portfolio.sizing import position_size
    from portfolio.risk_controls import apply_all_controls

    zscores   = compute_zscores(close_df)
    signals   = generate_signals(zscores)
    positions = position_size(signals, close_df)
    positions, _ = apply_all_controls(positions, close_df)

    daily_costs = daily_portfolio_costs(positions, close_df)

    cost_summary(daily_costs)

    print("\n--- Daily Costs (last 5 rows) ---")
    print(daily_costs.tail())