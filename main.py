"""Entrypoint. ALWAYS run from repo root:  python main.py  [--synthetic]"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

import config
from backtest.engine import run_backtest
from backtest.report import report


def load_csv(path: str) -> pd.DataFrame:
    """Load clean.py CSV output into the engine's canonical format."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    date_col = next((c for c in ("date", "datetime", "timestamp", "time")
                     if c in df.columns), None)
    assert date_col, f"{path}: no date column found in {list(df.columns)}"
    df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.drop(columns=[c for c in df.columns if "adj" in c], errors="ignore")

    need = {"open", "high", "low", "close", "volume"}
    missing = need - set(df.columns)
    assert not missing, f"{path}: missing columns {missing}"
    df = df[list(need)].astype(float)

    assert not df[["open", "high", "low", "close"]].isna().any().any(), \
        f"{path}: NaNs in OHLC — clean.py missed rows"
    assert len(df) >= 120, \
        f"{path}: only {len(df)} rows; need 120+ past indicator warmup. Pull more history."
    return df


def make_synthetic(n=900, seed=7) -> pd.DataFrame:
    """Regime-switching GBM — smoke-tests the engine. Never tune on this."""
    rng = np.random.default_rng(seed)
    drift = np.where(rng.random(n) < 0.5, 0.002, -0.001)
    for s in range(0, n, 60):
        drift[s:s + 60] = drift[s]
    rets = drift + rng.normal(0, 0.03, n)
    close = 30_000 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1) * (1 + rng.normal(0, 0.002, n)); open_[0] = close[0]
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    vol = rng.uniform(1e3, 5e3, n)
    ix = pd.date_range(end=pd.Timestamp.now("UTC").floor("D"), periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol}, index=ix)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--start", help="backtest start date, e.g. 2024-01-01")
    p.add_argument("--end", help="backtest end date, e.g. 2024-01-01")
    args = p.parse_args()

    if args.synthetic:
        report(run_backtest(make_synthetic(), "SYNTH-BTC"))
        return

    any_found = False
    for sym in config.SYMBOLS:
        path = os.path.join(config.DATA_DIR, f"{sym}{config.DATA_EXT}")
        if not os.path.exists(path):
            print(f"[skip] {path} not found — run data/fetch.py then data/clean.py first.")
            continue
        any_found = True
        df = load_csv(path)
        if args.start:
            df = df[df.index >= pd.Timestamp(args.start, tz="UTC")]
        if args.end:
            df = df[df.index < pd.Timestamp(args.end, tz="UTC")]
        report(run_backtest(df, sym, config.params_for(sym)))

    if not any_found:
        sys.exit("No data files. Run with --synthetic to smoke-test the engine.")


if __name__ == "__main__":
    main()