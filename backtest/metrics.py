# backtest/metrics.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, INITIAL_CAPITAL, ANNUALIZATION

def calculate_metrics(net_returns, equity_curve, daily_costs, positions, label="Strategy"):
    """
    Takes the backtest results and calculates all performance metrics.
    """

    # --- Returns ---
    total_return = (equity_curve.iloc[-1] / INITIAL_CAPITAL) - 1
    n_years = len(net_returns) / ANNUALIZATION
    annualized_return = (1 + total_return) ** (1 / n_years) - 1

    # --- Risk ---
    annualized_vol = net_returns.std() * np.sqrt(ANNUALIZATION)

    # --- Sharpe Ratio ---
    # Assume risk free rate of 0 for simplicity
    sharpe = annualized_return / annualized_vol if annualized_vol != 0 else 0

    # --- Drawdown ---
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # --- Costs ---
    total_costs = daily_costs.sum() * INITIAL_CAPITAL

    # --- Turnover ---
    avg_daily_turnover = positions.diff().abs().sum(axis=1).mean()

    # --- Hit Rate ---
    hit_rate = (net_returns > 0).sum() / len(net_returns)

    # --- Print Summary ---
    print(f"\n{'='*40}")
    print(f"  {label}")
    print(f"{'='*40}")
    print(f"  Period:              {net_returns.index[0].date()} to {net_returns.index[-1].date()}")
    print(f"  Starting Capital:    ${INITIAL_CAPITAL:,.0f}")
    print(f"  Ending Capital:      ${equity_curve.iloc[-1]:,.0f}")
    print(f"  Total Return:        {total_return*100:.1f}%")
    print(f"  Annualized Return:   {annualized_return*100:.1f}%")
    print(f"  Annualized Vol:      {annualized_vol*100:.1f}%")
    print(f"  Sharpe Ratio:        {sharpe:.2f}")
    print(f"  Max Drawdown:        {max_drawdown*100:.1f}%")
    print(f"  Hit Rate:            {hit_rate*100:.1f}%")
    print(f"  Avg Daily Turnover:  {avg_daily_turnover:.3f}")
    print(f"  Total Costs Paid:    ${total_costs:,.0f}")
    print(f"{'='*40}\n")

    return {
        "total_return":       total_return,
        "annualized_return":  annualized_return,
        "annualized_vol":     annualized_vol,
        "sharpe":             sharpe,
        "max_drawdown":       max_drawdown,
        "hit_rate":           hit_rate,
        "avg_daily_turnover": avg_daily_turnover,
        "total_costs":        total_costs
    }


if __name__ == "__main__":
    from backtest.engine import run_backtest

    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Run both strategies
    results_vol = run_backtest(close_df, use_vol_targeting=True)
    results_eq  = run_backtest(close_df, use_vol_targeting=False)

    # Calculate and print metrics for both
    metrics_vol = calculate_metrics(
        results_vol["net_returns"],
        results_vol["equity_curve"],
        results_vol["daily_costs"],
        results_vol["positions"],
        label="Volatility Targeted Strategy"
    )

    metrics_eq = calculate_metrics(
        results_eq["net_returns"],
        results_eq["equity_curve"],
        results_eq["daily_costs"],
        results_eq["positions"],
        label="Equal Weight Baseline"
    )

    # --- Side by side comparison ---
    print("\n--- Head to Head ---")
    print(f"{'Metric':<25} {'Vol Targeted':>15} {'Equal Weight':>15}")
    print("-" * 55)
    metrics_list = [
        ("Total Return",       "total_return",      "%"),
        ("Annualized Return",  "annualized_return", "%"),
        ("Annualized Vol",     "annualized_vol",    "%"),
        ("Sharpe Ratio",       "sharpe",            "x"),
        ("Max Drawdown",       "max_drawdown",      "%"),
        ("Hit Rate",           "hit_rate",          "%"),
    ]
    for label, key, unit in metrics_list:
        v = metrics_vol[key]
        e = metrics_eq[key]
        if unit == "%":
            print(f"  {label:<23} {v*100:>14.1f}% {e*100:>14.1f}%")
        else:
            print(f"  {label:<23} {v:>15.2f} {e:>15.2f}")