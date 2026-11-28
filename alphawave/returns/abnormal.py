"""Abnormal (alpha) returns: strip out the part of an asset's return explained by the market."""

from __future__ import annotations

import pandas as pd


def market_adjusted(asset_fwd: pd.DataFrame, market_fwd: pd.Series) -> pd.DataFrame:
    """Abnormal return = asset return - market return (implicit beta of 1)."""
    return asset_fwd.sub(market_fwd, axis=0)


def rolling_beta(
    asset_daily: pd.DataFrame, market_daily: pd.Series, window: int, min_periods: int
) -> pd.DataFrame:
    """Point-in-time beta at t from the ``window`` daily returns ending at t (inclusive).

    Only information available at the close of t is used, so the beta can be applied
    to returns that start at t without look-ahead.
    """
    if min_periods > window:
        raise ValueError("min_periods cannot exceed window")
    market = pd.DataFrame(
        {col: market_daily for col in asset_daily.columns}, index=asset_daily.index
    )
    valid = asset_daily.notna() & market.notna()
    x = asset_daily.where(valid)
    m = market.where(valid)

    def roll_mean(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.rolling(window, min_periods=min_periods).mean()

    cov = roll_mean(x * m) - roll_mean(x) * roll_mean(m)
    var = roll_mean(m * m) - roll_mean(m) ** 2
    return cov / var.where(var > 0)


def beta_adjusted(asset_fwd: pd.DataFrame, market_fwd: pd.Series, beta: pd.DataFrame) -> pd.DataFrame:
    """Abnormal return = asset return - beta_t * market return."""
    return asset_fwd - beta.mul(market_fwd, axis=0)
