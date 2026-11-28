"""Mechanical Stage 1 verdict. The thresholds live in config, not in the researcher's head."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PROMISING = "Promising"
INCONCLUSIVE = "Inconclusive"
REJECTED = "Rejected"


@dataclass(frozen=True)
class Verdict:
    label: str
    reasons: tuple[str, ...]
    checks: dict = field(default_factory=dict)


def _sample_failures(summary: dict, samples: dict) -> list[str]:
    failures = []
    if summary["n_dates"] < samples["min_dates"]:
        failures.append(f"{summary['n_dates']} dates < {samples['min_dates']}")
    if summary["n_obs"] < samples["min_obs"]:
        failures.append(f"{summary['n_obs']} observations < {samples['min_obs']}")
    if not summary["mean_assets_per_date"] >= samples["min_assets_per_date"]:
        failures.append(f"{summary['mean_assets_per_date']:.1f} assets per date < {samples['min_assets_per_date']}")
    return failures


def stage1_verdict(summary: dict, research_cfg: dict) -> Verdict:
    """Decide Rejected / Inconclusive / Promising from the primary-horizon summary.

    ``summary`` keys: n_dates, n_obs, mean_assets_per_date, mean_ic, ci_low, ci_high,
    adj_p, oos_same_sign, abnormal_mean_ic, abnormal_adj_p.
    """
    rules = research_cfg["verdict"]
    failures = _sample_failures(summary, research_cfg["samples"])
    if failures:
        return Verdict(INCONCLUSIVE, tuple(["insufficient sample: " + "; ".join(failures)]))
    ic = summary["mean_ic"]
    if not np.isfinite(ic):
        return Verdict(INCONCLUSIVE, ("primary-horizon IC is undefined (all NaN)",))

    expected = research_cfg.get("expected_sign")
    abn = summary["abnormal_mean_ic"]
    checks = {
        "significant": bool(summary["adj_p"] < rules["alpha"]),
        "large_enough": bool(abs(ic) >= rules["min_abs_ic"]),
        "ci_excludes_zero": bool(summary["ci_low"] > 0 or summary["ci_high"] < 0),
        "expected_sign": bool(expected is None or np.sign(ic) == np.sign(expected)),
        "oos_same_sign": bool(summary["oos_same_sign"]),
        "abnormal_same_sign": bool(np.isfinite(abn) and np.sign(abn) == np.sign(ic)),
        "abnormal_significant": bool(np.isfinite(summary["abnormal_adj_p"]) and summary["abnormal_adj_p"] < rules["alpha"]),
    }
    reasons: list[str] = []
    if not checks["significant"] and not checks["ci_excludes_zero"]:
        return Verdict(REJECTED, (f"no detectable effect: mean IC {ic:+.4f}, adjusted p = {summary['adj_p']:.3f}, "
                                  f"CI [{summary['ci_low']:+.4f}, {summary['ci_high']:+.4f}] contains zero",), checks)
    if checks["significant"] and not checks["expected_sign"]:
        return Verdict(REJECTED, (f"significant but opposite to the hypothesis (IC {ic:+.4f}, expected sign {expected:+d})",), checks)
    if checks["significant"] and rules["require_abnormal_same_sign"] and not (
        checks["abnormal_same_sign"] and checks["abnormal_significant"]
    ):
        return Verdict(REJECTED, (f"raw IC {ic:+.4f} is significant but abnormal-return IC {abn:+.4f} is not: "
                                  "the effect is market exposure (beta), not alpha",), checks)

    if not checks["significant"]:
        reasons.append(f"adjusted p = {summary['adj_p']:.3f} >= {rules['alpha']} after Bonferroni")
    if checks["significant"] and not checks["ci_excludes_zero"]:
        reasons.append(f"Newey-West test is significant but the bootstrap CI [{summary['ci_low']:+.4f}, "
                       f"{summary['ci_high']:+.4f}] contains zero")
    if not checks["large_enough"]:
        reasons.append(f"|mean IC| {abs(ic):.4f} < {rules['min_abs_ic']}")
    if rules["require_oos_same_sign"] and not checks["oos_same_sign"]:
        reasons.append("train and test IC disagree in sign")
    if reasons:
        return Verdict(INCONCLUSIVE, tuple(reasons), checks)
    return Verdict(PROMISING, (f"mean IC {ic:+.4f} (adjusted p = {summary['adj_p']:.2g}), survives abnormal returns "
                               "and the out-of-sample split",), checks)
