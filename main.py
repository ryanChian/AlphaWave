# main.py
"""
Runs the full pipeline end to end:
  1. Fetch fresh prices from Yahoo Finance
  2. Clean and combine them
  3. Run the backtest
  4. Print the performance report and save results

Usage:
  python3 main.py               # full run: fetch + clean + backtest
  python3 main.py --skip-fetch  # reuse existing data, just backtest
"""
import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipeline.fetch import fetch_futures_data
from pipeline.clean import clean_close_prices
from backtest.engine import run_backtest
from backtest.metrics import full_report, print_report
from config import DATA_DIR


def main(skip_fetch: bool = False):
    # --- 1 & 2. Data pipeline ---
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

    # --- 3. Backtest ---
    print("\n" + "=" * 46)
    print("STEP 3: Running backtest")
    print("=" * 46)
    equity, trades, positions = run_backtest()

    # --- 4. Report + save results ---
    report = full_report(equity, trades, positions)
    print_report(report)

    results_dir = os.path.join(DATA_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    equity.to_csv(os.path.join(results_dir, "equity_curve.csv"))
    positions.to_csv(os.path.join(results_dir, "positions.csv"))
    if not trades.empty:
        trades.to_csv(os.path.join(results_dir, "trades.csv"), index=False)
        print(f"\nSaved {len(trades)} trades, equity curve, and positions "
              f"to {results_dir}/")
    else:
        print(f"\nNo trades generated (signals still stubbed?). "
              f"Equity curve saved to {results_dir}/")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Reuse existing data instead of re-downloading")
    args = parser.parse_args()
    main(skip_fetch=args.skip_fetch)