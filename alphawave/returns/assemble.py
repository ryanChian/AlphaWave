"""Turn raw signal observations plus prices into a panel that satisfies the contract."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alphawave.data.panel import DEFAULT_HORIZONS, return_column
from alphawave.returns.abnormal import beta_adjusted, market_adjusted, rolling_beta
from alphawave.returns.forward import daily_returns, forward_returns, forward_sum

ABNORMAL_METHODS = ("market_adjusted", "beta_adjusted")


def _to_long(wide: pd.DataFrame, name: str) -> pd.Series:
    long = wide.rename_axis(index="date", columns="asset").stack(future_stack=True)
    return long.rename(name)


def _regime(market: pd.Series, window: int) -> pd.Series:
    sma = market.rolling(window, min_periods=window).mean()
    regime = pd.Series(np.where(market > sma, "bull", "bear"), index=market.index)
    return regime.where(sma.notna()).rename("regime")


def assemble_panel(
    observations: pd.DataFrame,
    prices: pd.DataFrame,
    market: pd.Series,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    abnormal_method: str = "beta_adjusted",
    beta_window: int = 252,
    beta_min_periods: int = 60,
    regime_window: int = 200,
) -> pd.DataFrame:
    """Join signal observations to forward, market and abnormal returns on a shared calendar.

    forward_return_{h}d and market_return_{h}d are compounded close-to-close returns.
    abnormal_return_{h}d is the cumulative abnormal return: the sum over t+1..t+h of the
    daily return minus beta_t (or 1) times the daily market return, with beta_t estimated
    from data up to t only.

    observations: long frame with ``asset``, ``date``, ``signal`` and optional extras
    (``sector``, ``market_cap``, ...). prices: wide closes (date x asset).
    market: market index level on the same calendar.
    """
    if abnormal_method not in ABNORMAL_METHODS:
        raise ValueError(f"abnormal_method must be one of {ABNORMAL_METHODS}")
    missing = {"asset", "date", "signal"} - set(observations.columns)
    if missing:
        raise ValueError(f"observations missing columns {sorted(missing)}")

    calendar = prices.index.intersection(market.dropna().index).sort_values()
    px = prices.loc[calendar]
    mkt = market.loc[calendar]
    asset_daily, market_daily = daily_returns(px), daily_returns(mkt)
    beta = rolling_beta(asset_daily, market_daily, beta_window, beta_min_periods)

    pieces = [_to_long(beta, "beta")]
    for h in horizons:
        asset_fwd = forward_returns(px, h)
        market_fwd = forward_returns(mkt, h)
        asset_car, market_car = forward_sum(asset_daily, h), forward_sum(market_daily, h)
        if abnormal_method == "beta_adjusted":
            abnormal = beta_adjusted(asset_car, market_car, beta)
        else:
            abnormal = market_adjusted(asset_car, market_car)
        market_wide = pd.DataFrame({c: market_fwd for c in px.columns}, index=calendar)
        pieces.append(_to_long(asset_fwd, return_column("forward_return", h)))
        pieces.append(_to_long(abnormal, return_column("abnormal_return", h)))
        pieces.append(_to_long(market_wide, return_column("market_return", h)))
    returns_long = pd.concat(pieces, axis=1).reset_index()

    obs = observations.copy()
    obs["date"] = pd.to_datetime(obs["date"])
    if "beta" in obs.columns:
        returns_long = returns_long.drop(columns="beta")
    panel = obs.merge(returns_long, on=["asset", "date"], how="inner")
    panel["year"] = panel["date"].dt.year
    regime = _regime(mkt, regime_window)
    panel["regime"] = panel["date"].map(regime)
    return panel.sort_values(["date", "asset"]).reset_index(drop=True)
