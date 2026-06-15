"""research/ic_analysis.py — Information Coefficient analysis.

Converts binary entry conditions to continuous signals and measures
how well each signal predicts forward returns.

Run: python research/ic_analysis.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

import config
from main import load_csv
from strategy.indicators import ema, rsi


# ── Signal construction ───────────────────────────────────────────────────────

def compute_ema_spread(close: pd.Series) -> pd.Series:
    """
    Continuous EMA signal.
    Binary version: EMA9 > EMA21 = enter (yes/no)
    Continuous version: how far apart are they, normalized by price?
    Positive = fast above slow (bullish)
    Negative = fast below slow (bearish)
    Larger magnitude = stronger signal
    """
    fast = ema(close, config.DEFAULTS["EMA_FAST"])
    slow = ema(close, config.DEFAULTS["EMA_SLOW"])
    return (fast - slow) / slow


def compute_rsi_signal(close: pd.Series) -> pd.Series:
    """
    Continuous RSI signal.
    Binary version: RSI between 35-65 = valid (yes/no)
    Continuous version: distance from RSI midpoint (50)
    Zero = perfectly neutral momentum
    Positive = above 50, bullish momentum
    Negative = below 50, bearish momentum
    We center it so the signal is strongest near 50
    and weakest at extremes (inverted U shape)
    """
    r = rsi(close, config.DEFAULTS["RSI_PERIOD"])
    # Distance from 50, inverted so extremes are weak signals
    # RSI of 50 = max signal strength (healthy momentum)
    # RSI of 30 or 70 = zero signal (too extreme)
    return 1 - abs(r - 50) / 50


def compute_forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    """Return over the next `horizon` days from today."""
    return close.pct_change(horizon).shift(-horizon)


# ── IC computation ────────────────────────────────────────────────────────────

def compute_ic(signal: pd.Series, forward_ret: pd.Series) -> tuple:
    """
    Spearman rank correlation between signal and forward return.
    Rank correlation is standard in finance because it's robust
    to outliers and doesn't assume normal distributions.
    Returns (ic, p_value, n_observations)
    """
    mask = signal.notna() & forward_ret.notna()
    if mask.sum() < 30:
        return np.nan, np.nan, 0
    ic, pval = spearmanr(signal[mask], forward_ret[mask])
    return ic, pval, mask.sum()


def ic_by_horizon(signal: pd.Series, close: pd.Series,
                  horizons: list) -> pd.DataFrame:
    """Compute IC across multiple forward return horizons."""
    rows = []
    for h in horizons:
        fwd = compute_forward_returns(close, h)
        ic, pval, n = compute_ic(signal, fwd)
        rows.append({
            "horizon_days": h,
            "IC":           round(ic, 4) if not np.isnan(ic) else np.nan,
            "p_value":      round(pval, 4) if not np.isnan(pval) else np.nan,
            "significant":  pval < 0.05 if not np.isnan(pval) else False,
            "n_obs":        n,
        })
    return pd.DataFrame(rows)


# ── Rolling IC — confidence intervals ─────────────────────────────────────────

def rolling_ic(signal: pd.Series, forward_ret: pd.Series,
               window: int = 252) -> pd.Series:
    """
    IC computed on a rolling window.
    Shows whether signal quality is stable over time or regime-dependent.
    Window of 252 = roughly 1 year of trading days.
    """
    ics = []
    idx = []
    for i in range(window, len(signal)):
        s = signal.iloc[i-window:i]
        f = forward_ret.iloc[i-window:i]
        ic, _, n = compute_ic(s, f)
        if n >= 30:
            ics.append(ic)
            idx.append(signal.index[i])
    return pd.Series(ics, index=idx)


# ── Main analysis ─────────────────────────────────────────────────────────────

def run_ic_analysis():
    horizons = [1, 5, 10, 21, 42]  # 1d, 1w, 2w, 1m, 2m
    ema_results = []
    rsi_results = []

    print("Loading data and computing signals across all 24 assets...\n")

    all_ema_signals = []
    all_rsi_signals = []
    all_fwd_5d = []

    for sym in config.SYMBOLS:
        path = os.path.join(config.DATA_DIR, f"{sym}{config.DATA_EXT}")
        if not os.path.exists(path):
            continue

        df = load_csv(path)
        close = df["close"]

        ema_sig = compute_ema_spread(close)
        rsi_sig = compute_rsi_signal(close)

        # Collect pooled signals across all assets for aggregate IC
        all_ema_signals.append(ema_sig)
        all_rsi_signals.append(rsi_sig)
        all_fwd_5d.append(compute_forward_returns(close, 5))

        # Per-asset IC at 5-day horizon
        fwd_5 = compute_forward_returns(close, 5)
        ema_ic, ema_p, ema_n = compute_ic(ema_sig, fwd_5)
        rsi_ic, rsi_p, rsi_n = compute_ic(rsi_sig, fwd_5)

        ema_results.append({
            "asset": sym,
            "IC_5d": round(ema_ic, 4) if not np.isnan(ema_ic) else np.nan,
            "p_val": round(ema_p, 4) if not np.isnan(ema_p) else np.nan,
            "sig":   "✓" if (not np.isnan(ema_p) and ema_p < 0.05) else "✗",
        })
        rsi_results.append({
            "asset": sym,
            "IC_5d": round(rsi_ic, 4) if not np.isnan(rsi_ic) else np.nan,
            "p_val": round(rsi_p, 4) if not np.isnan(rsi_p) else np.nan,
            "sig":   "✓" if (not np.isnan(rsi_p) and rsi_p < 0.05) else "✗",
        })

    # ── Pooled IC across all assets ───────────────────────────────────────────
    pooled_ema = pd.concat(all_ema_signals).dropna()
    pooled_rsi = pd.concat(all_rsi_signals).dropna()
    pooled_fwd = pd.concat(all_fwd_5d).dropna()

    print("=" * 60)
    print("EMA SPREAD SIGNAL — IC BY FORWARD HORIZON (pooled, all assets)")
    print("=" * 60)
    # Use first asset for horizon table as representative
    sym0 = config.SYMBOLS[0]
    df0 = load_csv(os.path.join(config.DATA_DIR,
                                f"{sym0}{config.DATA_EXT}"))
    ema_horizon = ic_by_horizon(
        compute_ema_spread(df0["close"]), df0["close"], horizons)
    print(ema_horizon.to_string(index=False))

    print()
    print("=" * 60)
    print("RSI SIGNAL — IC BY FORWARD HORIZON (pooled, all assets)")
    print("=" * 60)
    rsi_horizon = ic_by_horizon(
        compute_rsi_signal(df0["close"]), df0["close"], horizons)
    print(rsi_horizon.to_string(index=False))

    # ── Pooled IC summary ─────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("POOLED IC — ALL 24 ASSETS COMBINED (5-day forward return)")
    print("=" * 60)

    # Reset index to avoid index mismatch across assets
    pooled_ema_vals = pd.concat(all_ema_signals).reset_index(drop=True).dropna()
    pooled_rsi_vals = pd.concat(all_rsi_signals).reset_index(drop=True).dropna()
    pooled_fwd_vals = pd.concat(all_fwd_5d).reset_index(drop=True).dropna()

    # Align on shortest length
    min_len = min(len(pooled_ema_vals), len(pooled_fwd_vals))
    ema_pool_ic, ema_pool_p = spearmanr(
        pooled_ema_vals.iloc[:min_len], pooled_fwd_vals.iloc[:min_len])

    min_len2 = min(len(pooled_rsi_vals), len(pooled_fwd_vals))
    rsi_pool_ic, rsi_pool_p = spearmanr(
        pooled_rsi_vals.iloc[:min_len2], pooled_fwd_vals.iloc[:min_len2])

    print(f"EMA spread IC : {ema_pool_ic:.4f}  (p={ema_pool_p:.4f})  "
          f"{'SIGNIFICANT' if ema_pool_p < 0.05 else 'NOT SIGNIFICANT'}")
    print(f"RSI signal IC : {rsi_pool_ic:.4f}  (p={rsi_pool_p:.4f})  "
          f"{'SIGNIFICANT' if rsi_pool_p < 0.05 else 'NOT SIGNIFICANT'}")

    # ── Per-asset IC table ────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("PER-ASSET IC — EMA SPREAD (5-day horizon)")
    print("=" * 60)
    ema_df = pd.DataFrame(ema_results)
    print(ema_df.to_string(index=False))

    print()
    print("=" * 60)
    print("PER-ASSET IC — RSI SIGNAL (5-day horizon)")
    print("=" * 60)
    rsi_df = pd.DataFrame(rsi_results)
    print(rsi_df.to_string(index=False))

    # ── IC interpretation ─────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    print("IC < 0.02  : no meaningful signal")
    print("IC 0.02-0.05: weak but potentially tradeable")
    print("IC 0.05-0.10: good signal (industry standard)")
    print("IC > 0.10  : strong signal (rare in practice)")
    print()
    print(f"EMA pooled IC: {ema_pool_ic:.4f} → "
          f"{'Strong' if abs(ema_pool_ic) > 0.10 else 'Good' if abs(ema_pool_ic) > 0.05 else 'Weak' if abs(ema_pool_ic) > 0.02 else 'No signal'}")
    print(f"RSI pooled IC: {rsi_pool_ic:.4f} → "
          f"{'Strong' if abs(rsi_pool_ic) > 0.10 else 'Good' if abs(rsi_pool_ic) > 0.05 else 'Weak' if abs(rsi_pool_ic) > 0.02 else 'No signal'}")

    # ── Fundamental law estimate ───────────────────────────────────────────────
    print()
    print("=" * 60)
    print("FUNDAMENTAL LAW ESTIMATE  (IR = IC × √BR)")
    print("=" * 60)
    br = 259  # trades per year approximate
    ema_ir = abs(ema_pool_ic) * np.sqrt(br)
    rsi_ir = abs(rsi_pool_ic) * np.sqrt(br)
    print(f"Breadth (trades/year) : {br}")
    print(f"EMA signal IR estimate: {ema_ir:.3f}")
    print(f"RSI signal IR estimate: {rsi_ir:.3f}")
    print(f"Combined IR estimate  : {(ema_ir + rsi_ir) / 2:.3f}")


if __name__ == "__main__":
    # Create research folder if it doesn't exist
    os.makedirs("research", exist_ok=True)
    run_ic_analysis()