"""Latency-aware quantile portfolio backtest on daily returns.

Timeline for a signal observed at the close of day t with latency L:
  close t        signal known
  close t + L    trade at the close; costs charged on the turnover
  t + L + 1 ...  returns earned while the position is held
With L = 0 the strategy trades on the same close that produced the signal, which is
only achievable with a perfect market-on-close fill. L = 1 is the honest default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphawave.portfolio.costs import CostModel
from alphawave.research.quantiles import assign_quantiles


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame          # columns: gross, cost, net, turnover, gross_exposure
    positions: pd.DataFrame      # weights held at each close (date x asset)


def target_weights(
    panel: pd.DataFrame, n_quantiles: int, long_short: bool, min_assets: int = 5, sign: float = 1.0
) -> pd.DataFrame:
    """Equal-weight top quantile long (sum +1) and, if long_short, bottom quantile short (sum -1).

    ``sign = -1`` flips the signal so a negative-IC signal is traded the right way round.
    """
    frame = panel[["date", "asset", "signal"]].copy()
    frame["signal"] = frame["signal"] * sign
    frame["q"] = assign_quantiles(frame, n_quantiles, min_assets)
    frame["w"] = 0.0
    top, bottom = frame["q"] == n_quantiles, frame["q"] == 1
    frame.loc[top, "w"] = 1.0 / frame[top].groupby("date")["asset"].transform("count")
    if long_short:
        frame.loc[bottom, "w"] = -1.0 / frame[bottom].groupby("date")["asset"].transform("count")
    # Thin or untradeable dates stay in the frame with zero weights: the book goes flat
    # instead of silently carrying the previous target forward.
    return frame.pivot(index="date", columns="asset", values="w").fillna(0.0)


def run_backtest(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    latency_days: int,
    holding_days: int,
    costs: CostModel,
) -> BacktestResult:
    """Rebalance to ``weights`` every ``holding_days`` signal dates, ``latency_days`` late."""
    if latency_days < 0 or holding_days < 1:
        raise ValueError("latency_days must be >= 0 and holding_days >= 1")
    calendar = asset_returns.index
    assets = asset_returns.columns
    w = weights.reindex(columns=assets, fill_value=0.0)
    rebalance_dates = w.index[::holding_days]
    targets = w.loc[rebalance_dates].reindex(calendar).ffill().fillna(0.0)
    positions = targets.shift(latency_days).fillna(0.0)

    rets = asset_returns.fillna(0.0)
    gross = (positions.shift(1).fillna(0.0) * rets).sum(axis=1)
    turnover = positions.diff().abs().sum(axis=1)
    turnover.iloc[0] = positions.iloc[0].abs().sum()
    cost = turnover * costs.per_side_bps * 1e-4
    daily = pd.DataFrame({
        "gross": gross,
        "cost": cost,
        "net": gross - cost,
        "turnover": turnover,
        "gross_exposure": positions.abs().sum(axis=1),
    })
    return BacktestResult(daily=daily, positions=positions)


def segment_sign_weights(
    panel: pd.DataFrame, signs: list[tuple[pd.Timestamp, pd.Timestamp, float]],
    n_quantiles: int, long_short: bool, min_assets: int = 5,
) -> pd.DataFrame:
    """Build weights where each [start, end) date segment trades the signal with its own sign."""
    pieces = []
    for start, end, sign in signs:
        seg = panel[(panel["date"] >= start) & (panel["date"] < end)]
        if len(seg) and np.isfinite(sign) and sign != 0:
            pieces.append(target_weights(seg, n_quantiles, long_short, min_assets, sign))
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces).sort_index().fillna(0.0)
