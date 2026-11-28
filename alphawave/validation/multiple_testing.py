"""Multiple-testing correction. Every variation tried is a lottery ticket; pay for each one."""

from __future__ import annotations

import numpy as np


def bonferroni(p_value: float, n_tests: int) -> float:
    """Bonferroni-adjusted p-value: min(1, p * n)."""
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    if not np.isfinite(p_value):
        return float("nan")
    return float(min(1.0, p_value * n_tests))


def bonferroni_alpha(alpha: float, n_tests: int) -> float:
    """Per-test significance threshold that keeps the family-wise error at ``alpha``."""
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    return alpha / n_tests
