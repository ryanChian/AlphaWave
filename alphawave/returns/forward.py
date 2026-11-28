"""Vectorized return construction on wide (date x asset) price frames."""

from __future__ import annotations

import pandas as pd


def daily_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Close-to-close simple returns; the first row is NaN."""
    return prices / prices.shift(1) - 1.0


def forward_returns(prices: pd.DataFrame | pd.Series, horizon: int) -> pd.DataFrame | pd.Series:
    """Return from the close of t to the close of t + horizon, stamped at t.

    The last ``horizon`` rows are NaN: those outcomes have not happened yet.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return prices.shift(-horizon) / prices - 1.0


def forward_sum(daily: pd.DataFrame | pd.Series, horizon: int) -> pd.DataFrame | pd.Series:
    """Sum of the next ``horizon`` daily returns (t+1 .. t+horizon), stamped at t.

    Used for cumulative abnormal returns: summing daily abnormal returns avoids the
    compounding cross-terms (beta^2 x market^2) that make high-beta assets look like alpha
    when compounded returns are beta-adjusted.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return daily.rolling(horizon, min_periods=horizon).sum().shift(-horizon)


def equal_weight_market(prices: pd.DataFrame) -> pd.Series:
    """Equal-weight, daily-rebalanced index level built from the available assets each day."""
    mean_ret = daily_returns(prices).mean(axis=1, skipna=True).fillna(0.0)
    level = (1.0 + mean_ret).cumprod()
    return level.rename("market")
