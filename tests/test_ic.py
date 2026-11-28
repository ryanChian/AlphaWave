import math

import numpy as np
import pandas as pd
import pytest

from alphawave.research.ic import (
    ic_by_group,
    ic_by_horizon,
    periodic_ic,
    pooled_ic,
    pooled_ic_by_asset,
    summarize_ic,
)
from alphawave.research.stats import spearman


def test_periodic_ic_matches_per_date_spearman(panel):
    ic = periodic_ic(panel, "forward_return_5d")
    d0 = panel[panel["date"] == panel["date"].iloc[0]]
    assert ic.iloc[0] == pytest.approx(spearman(d0["signal"], d0["forward_return_5d"]))
    assert len(ic) == 300


def test_periodic_ic_perfect_and_min_assets():
    dates = pd.bdate_range("2020-01-01", periods=3)
    frame = pd.DataFrame({"date": np.repeat(dates, 4), "signal": np.tile([1.0, 2, 3, 4], 3),
                          "r": np.tile([0.1, 0.2, 0.3, 0.4], 3)})
    assert periodic_ic(frame, "r", min_assets=4).tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert periodic_ic(frame, "r", min_assets=5).empty


def test_periodic_ic_all_nan_does_not_crash(panel):
    assert periodic_ic(panel.assign(forward_return_5d=np.nan), "forward_return_5d").empty
    stats = summarize_ic(pd.Series(dtype=float), 5)
    assert stats["n_dates"] == 0 and math.isnan(stats["mean_ic"])


def test_summarize_ic_known_values():
    s = summarize_ic(pd.Series([0.1, 0.3, -0.1, 0.1]), horizon=1)
    assert s["mean_ic"] == pytest.approx(0.1)
    assert s["hit_rate"] == pytest.approx(0.75)
    assert s["ir"] == pytest.approx(0.1 / np.std([0.1, 0.3, -0.1, 0.1], ddof=1))


def test_pooled_ic_and_horizon_table(strong_panel):
    ic, n = pooled_ic(strong_panel, "forward_return_1d")
    assert n == len(strong_panel) and ic > 0.2
    table = ic_by_horizon(strong_panel, (1, 5))
    assert list(table["horizon"]) == [1, 5]
    assert (table["mean_ic"] > 0.2).all() and (table["nw_t"] > 10).all()


def test_null_signal_has_insignificant_ic(panel):
    table = ic_by_horizon(panel, (1,))
    assert abs(table.loc[0, "nw_t"]) < 3


def test_ic_by_group_and_asset(strong_panel):
    by_year = ic_by_group(strong_panel, "forward_return_1d", "year", horizon=1)
    assert set(by_year["year"]) == set(strong_panel["year"])
    assert ic_by_group(strong_panel, "forward_return_1d", "missing_col", 1).empty
    by_asset = pooled_ic_by_asset(strong_panel, "forward_return_1d")
    assert len(by_asset) == 20 and (by_asset["ic"] > 0).all()
