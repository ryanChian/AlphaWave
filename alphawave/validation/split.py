"""Chronological splits. Time series are never shuffled."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphawave.research.ic import periodic_ic, summarize_ic


def date_cutoff(dates: pd.Series | pd.Index, fraction: float) -> pd.Timestamp:
    """First date of the slice that starts ``fraction`` of the way through the unique dates."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")
    unique = np.sort(pd.unique(pd.Series(dates)))
    return pd.Timestamp(unique[int(len(unique) * fraction)])


def split_holdout(
    panel: pd.DataFrame, holdout_fraction: float, embargo: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Reserve the final ``holdout_fraction`` of dates. Stage 1 only ever sees the first part.

    ``embargo`` (use the longest horizon) drops that many dates from the end of the research
    window: their forward returns would otherwise be computed from holdout prices.
    """
    cutoff = date_cutoff(panel["date"], 1.0 - holdout_fraction)
    dates = np.sort(pd.unique(panel["date"]))
    cut_pos = int(np.searchsorted(dates, np.datetime64(cutoff)))
    research_end = pd.Timestamp(dates[max(cut_pos - embargo, 0)]) if embargo else cutoff
    return panel[panel["date"] < research_end].copy(), panel[panel["date"] >= cutoff].copy(), cutoff


def train_test_ic(
    panel: pd.DataFrame, return_col: str, horizon: int, train_fraction: float, min_assets: int = 5
) -> dict[str, float]:
    """Mean per-date IC on the earlier and later slice, and whether they agree in sign.

    A ``horizon``-day embargo is dropped from the end of the train slice so overlapping
    forward returns cannot straddle the boundary.
    """
    cutoff = date_cutoff(panel["date"], train_fraction)
    dates = np.sort(pd.unique(panel["date"]))
    cut_pos = int(np.searchsorted(dates, np.datetime64(cutoff)))
    embargo_start = pd.Timestamp(dates[max(cut_pos - horizon, 0)])
    train = summarize_ic(periodic_ic(panel[panel["date"] < embargo_start], return_col, min_assets), horizon)
    test = summarize_ic(periodic_ic(panel[panel["date"] >= cutoff], return_col, min_assets), horizon)
    same = bool(np.sign(train["mean_ic"]) == np.sign(test["mean_ic"])) if (
        np.isfinite(train["mean_ic"]) and np.isfinite(test["mean_ic"])) else False
    return {
        "cutoff": cutoff,
        "train_mean_ic": train["mean_ic"], "train_nw_t": train["nw_t"], "train_n_dates": train["n_dates"],
        "test_mean_ic": test["mean_ic"], "test_nw_t": test["nw_t"], "test_n_dates": test["n_dates"],
        "same_sign": same,
    }
