"""Stage 2: expanding-window walk-forward on the research window, then one untouched holdout.

The only parameter a study fits is the direction of the trade (the sign of the IC). In
each walk-forward fold that sign is estimated from data strictly before the fold, with
an embargo of one horizon, and then applied to the fold. The holdout uses the sign
estimated on the whole research window and is evaluated exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphawave.data.panel import return_column
from alphawave.portfolio.backtest import run_backtest, segment_sign_weights
from alphawave.portfolio.costs import CostModel
from alphawave.portfolio.metrics import performance_metrics
from alphawave.research.ic import periodic_ic


@dataclass(frozen=True)
class Stage2Result:
    folds: pd.DataFrame
    holdout: dict
    research: dict
    daily: pd.DataFrame
    holdout_start: pd.Timestamp
    verdict: str
    reasons: tuple[str, ...]


def _fitted_sign(panel: pd.DataFrame, before: pd.Timestamp, horizon: int, min_assets: int) -> float:
    dates = np.sort(pd.unique(panel["date"]))
    pos = int(np.searchsorted(dates, np.datetime64(before)))
    embargo_start = pd.Timestamp(dates[max(pos - horizon, 0)]) if pos else before
    train = panel[panel["date"] < embargo_start]
    ic = periodic_ic(train, return_column("forward_return", horizon), min_assets)
    return float(np.sign(ic.mean())) if len(ic) else 0.0


def _metrics(daily: pd.DataFrame, start, end, bcfg: dict) -> dict:
    window = daily[(daily.index >= start) & (daily.index < end)]
    boot = bcfg["bootstrap"]
    return performance_metrics(window, bcfg["annualization"], block=bcfg["holding_days"],
                               n_boot=boot["n_boot"], seed=boot["seed"], ci=boot["ci"])


def stage2_verdict(folds: pd.DataFrame, holdout: dict, thresholds: dict) -> tuple[str, tuple[str, ...]]:
    reasons = []
    positive = float((folds["sharpe"] > 0).mean()) if len(folds) else 0.0
    if positive < thresholds["min_positive_fold_fraction"]:
        reasons.append(f"only {positive:.0%} of walk-forward folds had positive net Sharpe "
                       f"(need {thresholds['min_positive_fold_fraction']:.0%})")
    sharpe = holdout.get("sharpe", np.nan)
    if not np.isfinite(sharpe) or sharpe < thresholds["min_sharpe"]:
        reasons.append(f"holdout net Sharpe {sharpe:.2f} < {thresholds['min_sharpe']}")
    if thresholds.get("require_edge_ci_above_zero", True):
        low = holdout.get("edge_ci_low_bps", np.nan)
        if not np.isfinite(low) or low <= 0:
            reasons.append(f"holdout net edge CI lower bound {low:.2f} bps is not above zero")
    return ("Trading candidate" if not reasons else "Predictive but not tradable"), tuple(reasons)


def run_stage2(
    panel: pd.DataFrame,
    asset_returns: pd.DataFrame,
    holdout_start: pd.Timestamp,
    research_cfg: dict,
    backtest_cfg: dict,
) -> Stage2Result:
    """``panel`` spans research window + holdout. ``asset_returns`` is daily (date x asset)."""
    horizon = research_cfg["primary_horizon"]
    min_assets = research_cfg["samples"]["min_assets_per_date"]
    research_dates = np.sort(pd.unique(panel.loc[panel["date"] < holdout_start, "date"]))
    n_folds = int(backtest_cfg["walk_forward_folds"])
    edges = [pd.Timestamp(research_dates[int(len(research_dates) * i / (n_folds + 1))])
             for i in range(1, n_folds + 1)] + [holdout_start]
    end_of_time = pd.Timestamp(panel["date"].max()) + pd.Timedelta(days=1)

    segments = [(edges[i], edges[i + 1], _fitted_sign(panel, edges[i], horizon, min_assets))
                for i in range(n_folds)]
    holdout_sign = _fitted_sign(panel, holdout_start, horizon, min_assets)
    segments.append((holdout_start, end_of_time, holdout_sign))

    weights = segment_sign_weights(panel, segments, backtest_cfg["quantiles"],
                                   backtest_cfg["long_short"], min_assets)
    costs = CostModel.from_config(backtest_cfg["costs"])
    result = run_backtest(weights, asset_returns, backtest_cfg["latency_days"],
                          backtest_cfg["holding_days"], costs)
    daily = result.daily

    fold_rows = []
    for i, (start, end, sign) in enumerate(segments[:-1], start=1):
        fold_rows.append({"fold": i, "start": start.date(), "end": end.date(), "sign": sign,
                          **_metrics(daily, start, end, backtest_cfg)})
    folds = pd.DataFrame(fold_rows)
    holdout = {"sign": holdout_sign, **_metrics(daily, holdout_start, end_of_time, backtest_cfg)}
    research = _metrics(daily, edges[0], holdout_start, backtest_cfg)
    verdict, reasons = stage2_verdict(folds, holdout, backtest_cfg["thresholds"])
    return Stage2Result(folds, holdout, research, daily, holdout_start, verdict, reasons)
