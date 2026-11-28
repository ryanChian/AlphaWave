"""Date-block bootstrap. Blocks of consecutive dates preserve the autocorrelation that
overlapping h-day returns create, so the block length defaults to the horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphawave.research.stats import rank


def block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block resample of positions 0..n-1, truncated to length n."""
    if n <= 0:
        return np.array([], dtype=int)
    block = int(max(1, min(block, n)))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def _interval(draws: np.ndarray, ci: float) -> tuple[float, float]:
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0:
        return float("nan"), float("nan")
    tail = (1.0 - ci) / 2.0
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))


def bootstrap_mean_ci(
    series: pd.Series, block: int, n_boot: int = 1000, seed: int = 7, ci: float = 0.95
) -> tuple[float, float, np.ndarray]:
    """Block-bootstrap CI for the mean of a date-indexed series (e.g. per-date IC)."""
    values = series.dropna().to_numpy(dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan"), np.array([])
    rng = np.random.default_rng(seed)
    draws = np.array([values[block_indices(len(values), block, rng)].mean() for _ in range(n_boot)])
    lo, hi = _interval(draws, ci)
    return lo, hi, draws


def bootstrap_pooled_ic_ci(
    panel: pd.DataFrame,
    return_col: str,
    block: int,
    n_boot: int = 1000,
    seed: int = 7,
    ci: float = 0.95,
    signal_col: str = "signal",
) -> tuple[float, float]:
    """Block-bootstrap CI for the pooled Spearman IC, resampling whole dates.

    Ranks are computed once on the full sample and held fixed; each replicate is the
    Pearson correlation of those ranks over resampled dates, built from per-date sums.
    """
    valid = panel.loc[panel[signal_col].notna() & panel[return_col].notna(), ["date", signal_col, return_col]]
    if len(valid) < 3:
        return float("nan"), float("nan")
    frame = pd.DataFrame({
        "date": valid["date"].to_numpy(),
        "x": rank(valid[signal_col].to_numpy(float)),
        "y": rank(valid[return_col].to_numpy(float)),
    })
    frame["xy"], frame["xx"], frame["yy"] = frame.x * frame.y, frame.x ** 2, frame.y ** 2
    frame["n"] = 1.0
    sums = frame.groupby("date", sort=True)[["n", "x", "y", "xy", "xx", "yy"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        n, sx, sy, sxy, sxx, syy = sums[block_indices(len(sums), block, rng)].sum(axis=0)
        cov = sxy - sx * sy / n
        var = (sxx - sx * sx / n) * (syy - sy * sy / n)
        draws[b] = cov / np.sqrt(var) if var > 0 else np.nan
    return _interval(draws, ci)
