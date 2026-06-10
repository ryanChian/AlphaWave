# backtest/engine.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, INITIAL_CAPITAL, ANNUALIZATION

def run_backtest(close_df):
    """
    Momentum strategy backtest.

    1. Build positions using momentum signal + Z-Score filter
    2. Rebalance monthly
    3. Calculate daily portfolio returns
    4. Apply transaction costs
    5. Track equity curve
    """
    from portfolio.sizing import build_positions

    print("Building positions...")
    positions, returns = build_positions(close_df)

    # Daily portfolio return = yesterday's positions x today's returns
    portfolio_returns = (positions.shift(1) * returns).sum(axis=1)

    # Transaction costs — only on rebalance days when positions change
    from backtest.costs import daily_portfolio_costs
    cost_dollars = daily_portfolio_costs(positions, close_df)
    daily_costs  = cost_dollars / INITIAL_CAPITAL   # dollars -> return units
    net_returns  = portfolio_returns - daily_costs

    # Equity curve
    cumulative   = (1 + net_returns).cumprod()
    equity_curve = cumulative * INITIAL_CAPITAL

    # Build trades DataFrame for metrics
    # For momentum strategy each rebalance is a trade
    rebalance_days = positions.index[positions.diff().abs().sum(axis=1) > 0]
    trades = []
    for date in rebalance_days:
        for ticker in positions.columns:
            pos_change = positions.loc[date, ticker] - (
                positions.shift(1).loc[date, ticker] if date != positions.index[0] else 0)
            if abs(pos_change) > 0.01:
                trades.append(dict(
                    ticker=ticker,
                    direction=np.sign(positions.loc[date, ticker]),
                    entry_date=date,
                    exit_date=date,
                    entry_price=close_df.loc[date, ticker] if date in close_df.index else np.nan,
                    exit_price=close_df.loc[date, ticker] if date in close_df.index else np.nan,
                    size=abs(positions.loc[date, ticker]),
                    pnl=portfolio_returns.loc[date] * INITIAL_CAPITAL,
                    exit_reason="rebalance"
                ))

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()

    print(f"\nBacktest complete:")
    print(f"  Trades:       {len(trades_df)}")
    print(f"  Final equity: ${equity_curve.iloc[-1]:,.0f}")

    return equity_curve, trades_df, positions, net_returns, daily_costs


if __name__ == "__main__":
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    equity, trades, positions, net_returns, costs = run_backtest(close_df)

    from backtest.metrics import full_report, print_report
    costs_total = costs.sum() * INITIAL_CAPITAL
    print_report(full_report(equity, trades, positions, costs_total))
    from backtest.metrics import print_annual_returns
    print_annual_returns(equity)