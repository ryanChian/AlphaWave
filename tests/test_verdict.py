import copy

import numpy as np
import pytest

from alphawave.config import CONFIG_DIR, read_yaml
from alphawave.reporting.verdict import INCONCLUSIVE, PROMISING, REJECTED, stage1_verdict

RCFG = read_yaml(CONFIG_DIR / "default_research.yaml")
GOOD = {"n_dates": 1000, "n_obs": 50_000, "mean_assets_per_date": 50.0, "mean_ic": 0.04,
        "ci_low": 0.02, "ci_high": 0.06, "adj_p": 0.001, "oos_same_sign": True,
        "abnormal_mean_ic": 0.035, "abnormal_adj_p": 0.002}


def verdict(**changes):
    return stage1_verdict({**GOOD, **changes}, RCFG)


def test_promising_when_every_check_passes():
    assert verdict().label == PROMISING


@pytest.mark.parametrize("changes, fragment", [
    ({"n_dates": 10}, "insufficient sample"),
    ({"n_obs": 100}, "insufficient sample"),
    ({"mean_assets_per_date": 2.0}, "insufficient sample"),
    ({"mean_ic": np.nan}, "undefined"),
])
def test_inconclusive_on_thin_or_missing_data(changes, fragment):
    v = verdict(**changes)
    assert v.label == INCONCLUSIVE and fragment in v.reasons[0]


def test_rejected_when_no_effect():
    v = verdict(adj_p=0.6, ci_low=-0.01, ci_high=0.02, mean_ic=0.005)
    assert v.label == REJECTED and "no detectable effect" in v.reasons[0]


def test_rejected_when_only_beta():
    v = verdict(abnormal_mean_ic=0.001, abnormal_adj_p=0.8)
    assert v.label == REJECTED and "beta" in v.reasons[0]


def test_rejected_when_sign_contradicts_hypothesis():
    cfg = copy.deepcopy(RCFG)
    cfg["expected_sign"] = -1
    assert stage1_verdict(GOOD, cfg).label == REJECTED


def test_inconclusive_when_oos_flips_or_small_or_bonferroni_bites():
    assert verdict(oos_same_sign=False).label == INCONCLUSIVE
    assert verdict(mean_ic=0.01, ci_low=0.005, ci_high=0.015, abnormal_mean_ic=0.01).label == INCONCLUSIVE
    v = verdict(ci_low=-0.001)
    assert v.label == INCONCLUSIVE and "contains zero" in v.reasons[0]
    v = verdict(adj_p=0.2)  # CI still excludes zero, but not significant after Bonferroni
    assert v.label == INCONCLUSIVE and "Bonferroni" in v.reasons[0]
