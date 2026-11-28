"""Quantile buckets: does the return rise monotonically with the signal?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphawave.research.stats import newey_west_mean, spearman


def assign_quantiles(
    panel: pd.DataFrame, n_quantiles: int, min_assets: int = 5, signal_col: str = "signal"
) -> pd.Series:
    """Per-date quantile label 1..n (n = highest signal). NaN where the date is too thin.

    Ties share an average rank, so tied assets always land in the same bucket (a 0/1 signal
    fills only the top bucket and one middle bucket). Breaking ties by row order would pick
    assets by ticker spelling. Dates where the signal has a single distinct value are dropped.
    """
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be >= 2")
    grouped = panel.groupby("date")[signal_col]
    pct = grouped.rank(method="average", pct=True)
    counts = grouped.transform("count")
    distinct = grouped.transform("nunique")
    bucket = np.ceil(pct * n_quantiles).clip(1, n_quantiles)
    enough = (counts >= max(min_assets, n_quantiles)) & (distinct >= 2) & panel[signal_col].notna()
    return bucket.where(enough).rename("quantile")


def quantile_returns(
    panel: pd.DataFrame,
    return_col: str,
    n_quantiles: int,
    horizon: int,
    min_assets: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Mean return by quantile (average of per-date means) and the per-date long-short spread."""
    frame = panel[["date", return_col]].assign(
        quantile=assign_quantiles(panel, n_quantiles, min_assets)
    )
    frame = frame.dropna()
    by_date = frame.groupby(["date", "quantile"])[return_col].mean().unstack("quantile")
    if by_date.empty:
        empty = pd.DataFrame(columns=["quantile", "mean_return", "n_dates"])
        return empty, pd.Series(dtype=float, name="long_short")
    table = pd.DataFrame({
        "quantile": by_date.columns.astype(int),
        "mean_return": by_date.mean().to_numpy(),
        "n_dates": by_date.count().to_numpy(),
    })
    top, bottom = float(n_quantiles), 1.0
    if top in by_date.columns and bottom in by_date.columns:
        spread = (by_date[top] - by_date[bottom]).dropna().rename("long_short")
    else:
        spread = pd.Series(dtype=float, name="long_short")
    return table, spread


def spread_summary(spread: pd.Series, horizon: int) -> dict[str, float]:
    """Mean long-short spread with a Newey-West t-stat (lags = horizon - 1)."""
    values = spread.dropna().to_numpy(dtype=float)
    if len(values) < 3:
        return {"mean_spread": np.nan, "nw_t": np.nan, "nw_p": np.nan, "n_dates": len(values)}
    nw = newey_west_mean(values, lags=max(horizon - 1, 0))
    return {"mean_spread": nw.params[0], "nw_t": nw.tstat[0], "nw_p": nw.pvalue[0], "n_dates": len(values)}


def monotonicity(table: pd.DataFrame) -> float:
    """Spearman correlation between quantile label and its mean return (+1 = perfectly monotone)."""
    if len(table) < 3:
        return float("nan")
    return spearman(table["quantile"].to_numpy(float), table["mean_return"].to_numpy(float))
