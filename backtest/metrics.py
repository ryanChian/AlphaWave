# backtest/metrics.py

import pandas as pd
import numpy as np
import os
import sys
from engine import run_backtest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, INITIAL_CAPITAL, ANNUALIZATION, LOOKBACK_WINDOWS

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
        "label":              label,
        "total_return":       total_return,
        "annualized_return":  annualized_return,
        "annualized_vol":     annualized_vol,
        "sharpe":             sharpe,
        "max_drawdown":       max_drawdown,
        "hit_rate":           hit_rate,
        "avg_daily_turnover": avg_daily_turnover,
        "total_costs":        total_costs
    }


def run_all_lookbacks(close_df):
    """
    Test every lookback window defined in config and compare results.
    """
    from backtest.engine import run_backtest
    from signals.trend import calculate_returns, calculate_trend_signal
    from signals.volatility import calculate_realized_volatility, calculate_position_sizes
    from portfolio.sizing import normalize_positions, apply_class_limits, apply_portfolio_vol_limit

    all_metrics = []

    for name, days in LOOKBACK_WINDOWS.items():
        print(f"\n--- Testing {name} signal ({days} days) ---")

        returns = close_df.pct_change()
        signal = calculate_trend_signal(close_df, lookback_days=days)
        realized_vol = calculate_realized_volatility(returns)
        positions = calculate_position_sizes(signal, realized_vol)
        positions = normalize_positions(positions)
        positions = apply_class_limits(positions)
        positions = apply_portfolio_vol_limit(positions, returns)

        # Resample to monthly
        positions_rebalanced = positions.resample("ME").last()
        positions_rebalanced = positions_rebalanced.reindex(positions.index, method="ffill")

        # Portfolio returns
        portfolio_returns = (positions_rebalanced.shift(1) * returns).sum(axis=1)

        # Costs
        turnover = positions_rebalanced.diff().abs().sum(axis=1)
        daily_cost = turnover * (5 / 10000)
        net_returns = portfolio_returns - daily_cost

        # Equity curve
        cumulative = (1 + net_returns).cumprod()
        equity_curve = cumulative * INITIAL_CAPITAL

        m = calculate_metrics(
            net_returns,
            equity_curve,
            daily_cost,
            positions_rebalanced,
            label=f"{name} Trend Signal ({days} days)"
        )
        all_metrics.append(m)

    return all_metrics


if __name__ == "__main__":
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    all_metrics = run_all_lookbacks(close_df)

    # --- Run combined signal strategy ---
    print("\n--- Testing Combined Signal (1M+3M+6M+12M) ---")
    results_combined = run_backtest(close_df, use_vol_targeting=True)
    metrics_combined = calculate_metrics(
        results_combined["net_returns"],
        results_combined["equity_curve"],
        results_combined["daily_costs"],
        results_combined["positions"],
        label="Combined Signal (1M+3M+6M+12M)"
    )
    all_metrics.append(metrics_combined)

    # --- Comparison table ---
    print("\n" + "="*70)
    print("  SIGNAL COMPARISON")
    print("="*70)
    print(f"  {'Signal':<20} {'Ann. Return':>12} {'Vol':>8} {'Sharpe':>8} {'MaxDD':>10} {'Costs':>10}")
    print("-"*70)
    for m in all_metrics:
        print(f"  {m['label']:<20} "
              f"{m['annualized_return']*100:>11.1f}% "
              f"{m['annualized_vol']*100:>7.1f}% "
              f"{m['sharpe']:>8.2f} "
              f"{m['max_drawdown']*100:>9.1f}% "
              f"${m['total_costs']:>9,.0f}")
    print("="*70)