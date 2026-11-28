import numpy as np
import pandas as pd
import pytest

from alphawave.validation import (
    bonferroni,
    bonferroni_alpha,
    bootstrap_ic_difference,
    date_cutoff,
    split_holdout,
    train_test_ic,
)


def test_date_cutoff_and_holdout(panel):
    cutoff = date_cutoff(panel["date"], 0.8)
    assert cutoff == sorted(panel["date"].unique())[240]
    research, holdout, cut = split_holdout(panel, 0.2)
    assert research["date"].max() < cut <= holdout["date"].min()
    assert research["date"].nunique() == 240 and holdout["date"].nunique() == 60
    embargoed, _, _ = split_holdout(panel, 0.2, embargo=20)
    assert embargoed["date"].nunique() == 220
    with pytest.raises(ValueError):
        date_cutoff(panel["date"], 1.0)


def test_train_test_same_sign_and_embargo(strong_panel, panel):
    res = train_test_ic(strong_panel, "forward_return_5d", 5, 0.6)
    assert res["same_sign"] and res["train_mean_ic"] > 0.2 and res["test_mean_ic"] > 0.2
    assert res["train_n_dates"] == 240 - 5  # embargo of one horizon
    flipped = strong_panel.copy()
    late = flipped["date"] >= res["cutoff"]
    flipped.loc[late, "signal"] *= -1
    assert not train_test_ic(flipped, "forward_return_5d", 5, 0.6)["same_sign"]


def test_bonferroni():
    assert bonferroni(0.01, 10) == pytest.approx(0.1)
    assert bonferroni(0.2, 10) == 1.0
    assert np.isnan(bonferroni(float("nan"), 3))
    assert bonferroni_alpha(0.05, 10) == pytest.approx(0.005)
    with pytest.raises(ValueError):
        bonferroni(0.1, 0)


def test_bootstrap_ic_difference_detects_and_rejects():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=500)
    a = pd.Series(0.10 + rng.standard_normal(500) * 0.1, index=dates)
    b = pd.Series(0.00 + rng.standard_normal(500) * 0.1, index=dates)
    res = bootstrap_ic_difference(a, b, block=5, n_boot=500)
    assert res["diff"] == pytest.approx(a.mean() - b.mean())
    assert res["ci_low"] > 0 and res["p_value"] < 0.01
    same = bootstrap_ic_difference(b, b + rng.standard_normal(500) * 0.01, block=5, n_boot=500)
    assert same["p_value"] > 0.05
    empty = bootstrap_ic_difference(a, pd.Series(dtype=float), block=5)
    assert np.isnan(empty["diff"])
