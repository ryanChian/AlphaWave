"""Mechanism test: if the story is right, the IC should be larger where the mechanism
is stronger. Compare two per-date IC series with a joint date-block bootstrap."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from alphawave.research.bootstrap import block_indices


def bootstrap_ic_difference(
    ic_a: pd.Series, ic_b: pd.Series, block: int, n_boot: int = 1000, seed: int = 7, ci: float = 0.95
) -> dict[str, float]:
    """Difference in mean IC (a - b), its bootstrap CI and a two-sided p-value.

    Dates are resampled jointly on the union calendar so cross-correlation between the
    two series is preserved; dates where a series is absent are ignored in its mean.
    """
    joined = pd.concat([ic_a.rename("a"), ic_b.rename("b")], axis=1).sort_index()
    a, b = joined["a"].to_numpy(float), joined["b"].to_numpy(float)
    if np.isfinite(a).sum() < 2 or np.isfinite(b).sum() < 2:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                "n_a": int(np.isfinite(a).sum()), "n_b": int(np.isfinite(b).sum())}
    observed = np.nanmean(a) - np.nanmean(b)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a resample can miss one series entirely
        for i in range(n_boot):
            idx = block_indices(len(joined), block, rng)
            draws[i] = np.nanmean(a[idx]) - np.nanmean(b[idx])
    draws = draws[np.isfinite(draws)]
    tail = (1.0 - ci) / 2.0
    # Two-sided p: how often the centred bootstrap distribution is at least as extreme.
    centred = draws - draws.mean()
    p_value = float(min(1.0, (np.abs(centred) >= abs(observed)).mean()))
    return {
        "diff": float(observed),
        "ci_low": float(np.quantile(draws, tail)),
        "ci_high": float(np.quantile(draws, 1 - tail)),
        "p_value": p_value,
        "n_a": int(np.isfinite(a).sum()),
        "n_b": int(np.isfinite(b).sum()),
    }
