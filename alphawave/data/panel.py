"""The standard panel contract every study must satisfy before any statistic is computed.

One row per (asset, date). ``signal`` is known at the close of ``date``. Every
``*_return_{h}d`` column is the return from the close of ``date`` to the close h
trading days later, so it is NOT known at ``date``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphawave.research.stats import spearman

DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 10, 20)
KEY_COLUMNS: tuple[str, ...] = ("asset", "date", "signal")
OPTIONAL_COLUMNS: tuple[str, ...] = ("sector", "market_cap", "beta", "year", "regime")
RETURN_KINDS: tuple[str, ...] = ("forward_return", "abnormal_return", "market_return")


class PanelValidationError(ValueError):
    """Raised when a panel breaks the contract. ``issues`` lists every problem found."""

    def __init__(self, issues: Sequence[str]):
        self.issues = list(issues)
        super().__init__("Panel failed validation:\n  - " + "\n  - ".join(self.issues))


@dataclass(frozen=True)
class ValidationReport:
    n_obs: int
    n_assets: int
    n_dates: int
    start: pd.Timestamp
    end: pd.Timestamp
    warnings: tuple[str, ...] = field(default_factory=tuple)


def return_column(kind: str, horizon: int) -> str:
    return f"{kind}_{horizon}d"


def panel_columns(horizons: Sequence[int] = DEFAULT_HORIZONS) -> list[str]:
    """Required columns of a panel for the given horizons."""
    cols = list(KEY_COLUMNS)
    for h in horizons:
        cols.extend(return_column(kind, h) for kind in RETURN_KINDS)
    return cols


def _structural_issues(panel: pd.DataFrame, horizons: Sequence[int]) -> list[str]:
    missing = [c for c in panel_columns(horizons) if c not in panel.columns]
    if missing:
        return [f"missing required columns: {missing}"]
    issues: list[str] = []
    if len(panel) == 0:
        return ["panel is empty"]
    if not pd.api.types.is_datetime64_any_dtype(panel["date"]):
        issues.append("'date' must be a datetime64 column")
    if panel["asset"].isna().any():
        issues.append("'asset' contains nulls")
    dupes = int(panel.duplicated(["asset", "date"]).sum())
    if dupes:
        issues.append(f"{dupes} duplicate (asset, date) rows")
    return issues


def _value_issues(panel: pd.DataFrame, horizons: Sequence[int]) -> list[str]:
    issues: list[str] = []
    signal = pd.to_numeric(panel["signal"], errors="coerce")
    if signal.notna().sum() == 0:
        issues.append("'signal' is entirely NaN or non-numeric")
    if np.isinf(signal.to_numpy(dtype=float)).any():
        issues.append("'signal' contains +/-inf")
    for h in horizons:
        for kind in RETURN_KINDS:
            col = return_column(kind, h)
            values = pd.to_numeric(panel[col], errors="coerce").to_numpy(dtype=float)
            if np.isinf(values).any():
                issues.append(f"'{col}' contains +/-inf")
            if (values <= -1.0).any():
                issues.append(f"'{col}' has returns <= -100%, check price units")
    return issues


def validate_panel(
    panel: pd.DataFrame,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    lookahead_config: dict | None = None,
) -> ValidationReport:
    """Block a bad panel (raise) or return summary stats plus non-fatal warnings."""
    issues = _structural_issues(panel, horizons)
    if not issues:
        issues = _value_issues(panel, horizons)
    if issues:
        raise PanelValidationError(issues)
    warnings = list(lookahead_warnings(panel, **(lookahead_config or {})))
    return ValidationReport(
        n_obs=int(panel["signal"].notna().sum()),
        n_assets=int(panel["asset"].nunique()),
        n_dates=int(panel["date"].nunique()),
        start=pd.Timestamp(panel["date"].min()),
        end=pd.Timestamp(panel["date"].max()),
        warnings=tuple(warnings),
    )


def lookahead_warnings(
    panel: pd.DataFrame, max_plausible_ic: float = 0.25, lag_ratio: float = 5.0
) -> list[str]:
    """Heuristic leak detector. Real daily signals rarely exceed |IC| ~ 0.1.

    1. |pooled IC| against the 1-day forward return above ``max_plausible_ic``.
    2. The IC collapses when the signal is lagged one more day: a genuine signal
       decays gradually; one built from tomorrow's price decays almost to zero.
    """
    if "forward_return_1d" not in panel.columns:
        return []
    ordered = panel.sort_values(["asset", "date"])
    ic_now = spearman(ordered["signal"], ordered["forward_return_1d"])
    if not np.isfinite(ic_now):
        return []
    warnings: list[str] = []
    if abs(ic_now) > max_plausible_ic:
        warnings.append(
            f"pooled 1d IC = {ic_now:.3f} exceeds {max_plausible_ic}: check the signal for look-ahead"
        )
    lagged = ordered.groupby("asset", sort=False)["signal"].shift(1)
    ic_lag = spearman(lagged, ordered["forward_return_1d"])
    if abs(ic_now) > 0.1 and (not np.isfinite(ic_lag) or abs(ic_now) > lag_ratio * abs(ic_lag)):
        warnings.append(
            f"1d IC drops from {ic_now:.3f} to {ic_lag:.3f} when the signal is lagged one day: "
            "signal may use same-day or future information"
        )
    return warnings
