"""Signal generation. Six entry conditions, evaluated on bar t close,
executed at bar t+1 open (the engine enforces next-bar execution).

Entry = EMA cross  AND  RSI band  AND  above 50-SMA  AND  above 200-SMA
        AND volume confirmation  AND  minimum EMA gap.
The last two kill false crossovers: a real breakout has participation
(volume) and separation (gap). A noise cross has neither."""
import pandas as pd

import config
from .indicators import ema, sma, rsi, zscore, crossed_above


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, v = df["close"], df["volume"]

    df["ema_fast"]  = ema(c, config.EMA_FAST)
    df["ema_slow"]  = ema(c, config.EMA_SLOW)
    df["rsi"]       = rsi(c, config.RSI_PERIOD)
    df["trend_sma"] = sma(c, config.TREND_SMA)
    df["zscore"]    = zscore(c, config.ZSCORE_WINDOW)
    df["sma_200"]   = sma(c, config.REGIME_SMA)
    df["vol_avg"]   = v.rolling(config.VOLUME_AVG_WINDOW).mean()

    rule_cross  = crossed_above(df["ema_fast"], df["ema_slow"])
    rule_rsi    = df["rsi"].between(config.RSI_MIN, config.RSI_MAX)
    rule_trend  = c > df["trend_sma"]
    rule_regime = c > df["sma_200"]

    # Confirmation 1: real breakouts come with volume
    if config.VOLUME_CONFIRMATION:
        rule_volume = v >= df["vol_avg"] * config.VOLUME_MULTIPLIER
    else:
        rule_volume = pd.Series(True, index=df.index)

    # Confirmation 2: cross must have separation, not a graze
    rule_gap = (df["ema_fast"] / df["ema_slow"] - 1.0) >= config.EMA_GAP_MIN

    df["entry_signal"] = (rule_cross & rule_rsi & rule_trend & rule_regime
                          & rule_volume & rule_gap)
    df["zscore_exit"] = df["zscore"] < config.ZSCORE_EXIT

    warmup = max(config.TREND_SMA, config.RSI_PERIOD, config.ZSCORE_WINDOW,
                 config.EMA_SLOW, config.REGIME_SMA, config.VOLUME_AVG_WINDOW) + 1
    df.iloc[:warmup, df.columns.get_indexer(["entry_signal"])] = False
    return df