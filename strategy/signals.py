"""Signal generation with three entry modes:

CROSS    — enter when EMA(fast) crosses above EMA(slow). Patient, rare.
           Best for BTC whose trends are clean and sustained.

SLOPE    — enter when the 50-SMA slope is positive over a lookback window
           AND all regime/RSI/volume filters pass. Asks one question:
           is the medium-term trend pointing up right now?
           Fires more consistently throughout a trend than a single cross.

PULLBACK — (kept for reference, not currently used)

Signals evaluated on bar t close, executed at bar t+1 open (engine enforces)."""
import pandas as pd

import config
from .indicators import ema, sma, rsi, zscore, crossed_above


def add_signals(df: pd.DataFrame, p=None) -> pd.DataFrame:
    if p is None:
        p = config.params_for("__defaults__")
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