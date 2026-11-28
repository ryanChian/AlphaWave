"""Statistical primitives, numpy only: Spearman correlation and Newey-West HAC regression.

Overlapping h-day forward returns are autocorrelated by construction (consecutive
observations share h-1 days), so ordinary standard errors overstate significance.
Newey-West with ``lags = h - 1`` is the standard correction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_CORR_OBS = 3


def rank(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based. NaNs stay NaN."""
    return pd.Series(values, dtype="float64").rank(method="average").to_numpy()


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation on pairwise-complete observations; NaN when undefined."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < MIN_CORR_OBS:
        return float("nan")
    xm = x[mask] - x[mask].mean()
    ym = y[mask] - y[mask].mean()
    denom = math.sqrt(float(xm @ xm) * float(ym @ ym))
    if denom == 0.0:
        return float("nan")
    return float(xm @ ym) / denom


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation on pairwise-complete observations; NaN when undefined."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < MIN_CORR_OBS:
        return float("nan")
    return pearson(rank(x[mask]), rank(y[mask]))


def normal_two_sided_p(t_stat: float) -> float:
    """Two-sided p-value under a standard normal reference distribution."""
    if not np.isfinite(t_stat):
        return float("nan")
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


@dataclass(frozen=True)
class OLSResult:
    """Regression output with Newey-West (Bartlett kernel) standard errors."""

    params: tuple[float, ...]
    se: tuple[float, ...]
    tstat: tuple[float, ...]
    pvalue: tuple[float, ...]
    r2: float
    nobs: int
    lags: int


def _nan_result(k: int, nobs: int, lags: int) -> OLSResult:
    nan = tuple(float("nan") for _ in range(k))
    return OLSResult(nan, nan, nan, nan, float("nan"), nobs, lags)


def newey_west_ols(y: np.ndarray, x: np.ndarray | None, lags: int) -> OLSResult:
    """OLS of ``y`` on a constant plus ``x`` with Newey-West HAC standard errors.

    ``x`` may be None (intercept only, i.e. a HAC test of the mean), 1-D or 2-D.
    Rows with any non-finite value are dropped. No small-sample df correction is applied.
    Coefficient order: intercept first, then the columns of ``x``.
    """
    if lags < 0:
        raise ValueError("lags must be >= 0")
    y = np.asarray(y, dtype=float).ravel()
    if x is None:
        design = np.ones((len(y), 1))
    else:
        x = np.asarray(x, dtype=float)
        x = x.reshape(len(y), -1)
        design = np.column_stack([np.ones(len(y)), x])
    k = design.shape[1]
    mask = np.isfinite(y) & np.isfinite(design).all(axis=1)
    y, design = y[mask], design[mask]
    n = len(y)
    if n <= k:
        return _nan_result(k, n, lags)
    xtx = design.T @ design
    if np.linalg.matrix_rank(xtx) < k:
        return _nan_result(k, n, lags)
    xtx_inv = np.linalg.inv(xtx)
    beta = xtx_inv @ design.T @ y
    resid = y - design @ beta
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 0, beta / se, np.nan)
    pvals = tuple(normal_two_sided_p(float(t)) for t in tstat)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else float("nan")
    return OLSResult(
        params=tuple(float(b) for b in beta),
        se=tuple(float(s) for s in se),
        tstat=tuple(float(t) for t in tstat),
        pvalue=pvals,
        r2=r2,
        nobs=n,
        lags=lags,
    )


def newey_west_mean(values: np.ndarray, lags: int) -> OLSResult:
    """HAC test that the mean of ``values`` is zero."""
    return newey_west_ols(values, None, lags)
