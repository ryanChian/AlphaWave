"""Vectorized indicators. Pure functions: Series in, Series out. No state, no I/O."""
import numpy as np
import pandas as pd


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean()


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (the 'standard formula' your outline calls for).
    Most beginner implementations use a simple rolling mean — that is NOT
    standard RSI and will give different signals than TradingView."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder smoothing == EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(100.0).where(avg_loss.notna(), np.nan)


def zscore(close: pd.Series, window: int) -> pd.Series:
    """Rolling z-score of close. ddof=0 to match the outline's population std."""
    mean = close.rolling(window).mean()
    std = close.rolling(window).std(ddof=0)
    return (close - mean) / std.replace(0.0, np.nan)


def crossed_above(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """True on the bar where fast closes above slow having been <= on prior bar."""
    return (fast > slow) & (fast.shift(1) <= slow.shift(1))
