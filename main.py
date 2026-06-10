# main.py
"""
Runs the full pipeline end to end for the hybrid momentum strategy:
  1. Fetch fresh prices from Yahoo Finance
  2. Clean and combine them
  3. Build positions + run the vectorized backtest
  4. Print performance report + year-by-year table, save results

Usage:
  python3 main.py               # full run: fetch + clean + backtest
  python3 main.py --skip-fetch  # reuse existing data, just backtest
"""
import os
import sys
import argparse

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipeline.fetch import fetch_futures_data
from pipeline.clean import clean_close_prices
from backtest.engine import run_backtest
from backtest.metrics import (full_report, print_report,
                              print_annual_returns)
from config import DATA_DIR, INITIAL_CAPITAL


def main(skip_fetch: bool = False):
    if skip_fetch:
        print("Skipping fetch — using existing data in data/processed/\n")
    else:
        print("=" * 46)
        print("STEP 1: Fetching futures data")
        print("=" * 46)
        fetch_futures_data()

        print("\n" + "=" * 46)
        print("STEP 2: Cleaning data")
        print("=" * 46)
        clean_close_prices()

    print("\n" + "=" * 46)
    print("STEP 3: Running backtest")
    print("=" * 46)
    path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    equity, trades, positions, net_returns, daily_costs = run_backtest(close_df)

    # NOTE: per-trade stats (hit rate, profit factor, hold days) are
    # excluded — the rebalance log isn't round-trip trades, so those
    # numbers would be meaningless. Portfolio-level metrics are correct.
    costs_total = daily_costs.sum() * INITIAL_CAPITAL
    report = full_report(equity, pd.DataFrame(), positions, costs_total)
    print_report(report)
    print_annual_returns(equity)

    results_dir = os.path.join(DATA_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    equity.to_csv(os.path.join(results_dir, "equity_curve.csv"))
    positions.to_csv(os.path.join(results_dir, "positions.csv"))
    net_returns.to_csv(os.path.join(results_dir, "net_returns.csv"))
    if not trades.empty:
        trades.to_csv(os.path.join(results_dir, "rebalance_log.csv"), index=False)
    print(f"\nSaved equity curve, positions, net returns, and rebalance log "
          f"to {results_dir}/")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Reuse existing data instead of re-downloading")
    args = parser.parse_args()
    main(skip_fetch=args.skip_fetch)