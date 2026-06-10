"""Signal generation. Input: OHLCV DataFrame (data contract). Output: same frame
with indicator + signal columns. Signals are evaluated on bar t's CLOSE and are
only actionable at bar t+1's OPEN — the backtester enforces that, not this file."""
import pandas as pd

import config
from .indicators import ema, sma, rsi, zscore, crossed_above


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]

    df["ema_fast"] = ema(c, config.EMA_FAST)
    df["ema_slow"] = ema(c, config.EMA_SLOW)
    df["rsi"] = rsi(c, config.RSI_PERIOD)
    df["trend_sma"] = sma(c, config.TREND_SMA)
    df["zscore"] = zscore(c, config.ZSCORE_WINDOW)

    rule_cross = crossed_above(df["ema_fast"], df["ema_slow"])
    rule_rsi = df["rsi"].between(config.RSI_MIN, config.RSI_MAX)
    rule_trend = c > df["trend_sma"]

    df["entry_signal"] = rule_cross & rule_rsi & rule_trend
    df["zscore_exit"] = df["zscore"] < config.ZSCORE_EXIT

    warmup = max(config.TREND_SMA, config.RSI_PERIOD, config.ZSCORE_WINDOW,
                 config.EMA_SLOW) + 1
    df.iloc[:warmup, df.columns.get_indexer(["entry_signal"])] = False
    return df