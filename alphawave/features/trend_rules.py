"""Signal generation with three entry modes:

CROSS    — enter when EMA(fast) crosses above EMA(slow). Patient, rare.
           Best for BTC whose trends are clean and sustained.

SLOPE    — enter when the 50-SMA slope is positive over a lookback window
           AND all regime/RSI/volume filters pass. Asks one question:
           is the medium-term trend pointing up right now?
           Fires more consistently throughout a trend than a single cross.

PULLBACK — (kept for reference, not currently used)

Signals evaluated on bar t close, executed at bar t+1 open (engine enforces).
Ported unchanged in logic from AlphaWave 1.0 (strategy/signals.py)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pandas as pd

from alphawave.features.indicators import crossed_above, ema, rsi, sma, zscore

INT_PARAMS = ("EMA_FAST", "EMA_SLOW", "RSI_PERIOD", "TREND_SMA", "REGIME_SMA",
              "SLOPE_LOOKBACK", "ZSCORE_WINDOW", "VOLUME_AVG_WINDOW", "RSI_MIN", "RSI_MAX")


def params_for(symbol: str, defaults: dict, symbol_params: dict | None = None,
               overrides: dict | None = None) -> SimpleNamespace:
    """Merge defaults, the symbol's tuned parameters and ad-hoc overrides (new object)."""
    merged = copy.deepcopy(defaults)
    merged.update((symbol_params or {}).get(symbol, {}))
    merged.update(overrides or {})
    for key in INT_PARAMS:
        if key in merged:
            merged[key] = int(merged[key])
    return SimpleNamespace(**merged)


def add_signals(df: pd.DataFrame, p: SimpleNamespace) -> pd.DataFrame:
    df = df.copy()
    c, v = df["close"], df["volume"]

    df["ema_fast"]  = ema(c, p.EMA_FAST)
    df["ema_slow"]  = ema(c, p.EMA_SLOW)
    df["sma_50"]    = sma(c, p.TREND_SMA)
    df["sma_200"]   = sma(c, p.REGIME_SMA)
    df["rsi"]       = rsi(c, p.RSI_PERIOD)
    df["zscore"]    = zscore(c, p.ZSCORE_WINDOW)
    df["vol_avg"]   = v.rolling(p.VOLUME_AVG_WINDOW).mean()

    # --- Shared filters (all modes) ---
    rule_rsi    = df["rsi"].between(p.RSI_MIN, p.RSI_MAX)
    rule_regime = c > df["sma_200"]          # must be in bull macro
    rule_trend  = c > df["sma_50"]           # must be above 50-SMA

    if p.VOLUME_CONFIRMATION:
        rule_volume = v >= df["vol_avg"] * p.VOLUME_MULTIPLIER
    else:
        rule_volume = pd.Series(True, index=df.index)

    # --- Entry signal (mode-specific) ---
    if p.ENTRY_MODE == "slope":
        # 50-SMA today must be higher than it was SLOPE_LOOKBACK days ago.
        # N=1 is too noisy (single-day tick). N=5 means "up over the past week."
        # tune.py will find the best N.
        slope_positive = df["sma_50"] > df["sma_50"].shift(int(p.SLOPE_LOOKBACK))
        # Also require 200-SMA itself to be sloping up — double momentum gate
        regime_slope   = df["sma_200"] > df["sma_200"].shift(int(p.SLOPE_LOOKBACK))
        rule_entry = slope_positive & regime_slope

    elif p.ENTRY_MODE == "pullback":
        uptrend    = df["ema_fast"] > df["ema_slow"]
        touched    = df["low"] <= df["ema_slow"]
        held       = c > df["ema_slow"]
        rule_entry = uptrend & touched & held

    else:  # "cross" — default BTC mode
        rule_entry = crossed_above(df["ema_fast"], df["ema_slow"])

    df["entry_signal"] = (rule_entry & rule_rsi & rule_regime
                          & rule_trend & rule_volume)
    df["zscore_exit"]  = df["zscore"] < p.ZSCORE_EXIT

    warmup = max(p.TREND_SMA, p.RSI_PERIOD, p.ZSCORE_WINDOW,
                 p.EMA_SLOW, p.REGIME_SMA, p.VOLUME_AVG_WINDOW,
                 int(p.SLOPE_LOOKBACK)) + 1
    df.iloc[:warmup, df.columns.get_indexer(["entry_signal"])] = False
    return df
