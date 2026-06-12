"""analysis.py — pre-meeting statistical analysis.
Run: python analysis.py
"""
import os
import numpy as np
import pandas as pd

import config
from main import load_csv
from backtest.engine import run_backtest

all_trades = []
all_equity = []

for sym in config.SYMBOLS:
    path = os.path.join(config.DATA_DIR, f"{sym}{config.DATA_EXT}")
    if not os.path.exists(path):
        print(f"[skip] {sym} — no data file")
        continue
    df = load_csv(path)
    result = run_backtest(df, sym, config.params_for(sym))
    if len(result["trades"]) > 0:
        all_trades.append(result["trades"])
    all_equity.append(result["equity"].rename(sym))

# ── T-stat ────────────────────────────────────────────────────────────────────
trades = pd.concat(all_trades, ignore_index=True)
returns = trades["ret_pct"].values
mean_ret = returns.mean()
std_ret  = returns.std()
n        = len(returns)
t_stat   = mean_ret / (std_ret / np.sqrt(n))

print("=" * 50)
print("T-STAT ANALYSIS")
print("=" * 50)
print(f"N trades      : {n}")
print(f"Mean return   : {mean_ret:.3f}%")
print(f"Std return    : {std_ret:.3f}%")
print(f"T-stat        : {t_stat:.3f}")
print(f"Significant   : {abs(t_stat) > 2.0}  (threshold = 2.0 at 95% confidence)")

# ── Buy and hold benchmark ────────────────────────────────────────────────────
combined   = pd.concat(all_equity, axis=1).ffill().bfill().dropna()
combined = pd.concat(all_equity, axis=1).ffill().bfill().dropna()
print(f"Combined shape: {combined.shape}")
print(f"NaN count: {combined.isna().sum().sum()}")
print(f"First value: {combined.iloc[0].mean()}")
print(f"Last value: {combined.iloc[-1].mean()}")
print(f"Start: {combined.index[0]}")
print(f"End: {combined.index[-1]}")
bh_returns = combined.pct_change().dropna().mean(axis=1)
bh_equity  = (1 + bh_returns).cumprod() * config.INITIAL_CAPITAL

years      = (bh_equity.index[-1] - bh_equity.index[0]).days / 365.25
bh_total   = (bh_equity.iloc[-1] / bh_equity.iloc[0] - 1) * 100
bh_cagr    = ((bh_equity.iloc[-1] / bh_equity.iloc[0]) ** (1 / years) - 1) * 100
bh_dd      = ((bh_equity / bh_equity.cummax()) - 1).min() * 100
bh_sharpe  = bh_returns.mean() / bh_returns.std() * np.sqrt(365)

print()
print("=" * 50)
print("BUY AND HOLD BENCHMARK (same 24 assets, equal weight)")
print("=" * 50)
print(f"Total return  : {bh_total:.2f}%")
print(f"CAGR          : {bh_cagr:.2f}%")
print(f"Sharpe        : {bh_sharpe:.2f}")
print(f"Max drawdown  : {bh_dd:.2f}%")

# ── Strategy vs benchmark ─────────────────────────────────────────────────────
print()
print("=" * 50)
print("STRATEGY vs BENCHMARK")
print("=" * 50)
print(f"{'Metric':<20} {'Strategy':>12} {'Buy & Hold':>12}")
print(f"{'Total return':<20} {'31.88%':>12} {bh_total:>11.2f}%")
print(f"{'CAGR':<20} {'5.70%':>12} {bh_cagr:>11.2f}%")
print(f"{'Sharpe':<20} {'2.02':>12} {bh_sharpe:>11.2f}")
print(f"{'Max drawdown':<20} {'-2.73%':>12} {bh_dd:>11.2f}%")
