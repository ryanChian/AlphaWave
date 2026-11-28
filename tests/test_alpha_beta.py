import numpy as np
import pandas as pd
import pytest

from alphawave.research.alpha_beta import (
    available_factors,
    ic_vs_market,
    long_short_market_regression,
    neutralize_signal,
    neutralized_ic,
    raw_vs_abnormal_ic,
)
from alphawave.research.stats import pearson


def _beta_panel(n_assets=30, n_dates=250, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    beta = rng.uniform(0.5, 1.5, n_assets)
    frame = pd.DataFrame({"date": np.repeat(dates, n_assets), "asset": np.tile(np.arange(n_assets), n_dates),
                          "beta": np.tile(beta, n_dates)})
    mkt = np.repeat(0.01 + rng.standard_normal(n_dates) * 0.002, n_assets)  # always-up market
    frame["sector"] = np.where(frame["asset"] % 2 == 0, "a", "b")
    frame["market_cap"] = np.exp(rng.normal(20, 1, len(frame)))
    frame["signal"] = frame["beta"] + rng.standard_normal(len(frame)) * 0.05
    noise = rng.standard_normal(len(frame)) * 0.002
    frame["forward_return_1d"] = frame["beta"] * mkt + noise
    frame["abnormal_return_1d"] = noise
    frame["market_return_1d"] = mkt
    return frame


def test_raw_vs_abnormal_exposes_beta_signal():
    t = raw_vs_abnormal_ic(_beta_panel(), (1,)).iloc[0]
    assert t["raw_mean_ic"] > 0.5
    assert abs(t["abnormal_mean_ic"]) < 0.05
    assert abs(t["retained_fraction"]) < 0.1


def test_neutralize_removes_factor_exposure():
    panel = _beta_panel()
    neutral = neutralize_signal(panel, ["beta", "market_cap", "sector"])
    assert neutral.notna().all()
    for _, g in panel.assign(n=neutral).groupby("date"):
        assert abs(pearson(g["n"], g["beta"])) < 1e-8
        break
    assert neutralize_signal(panel, []).isna().all()
    assert available_factors(panel) == ["beta", "market_cap", "sector"]
    table = neutralized_ic(panel, (1,), ["beta"])
    assert table.loc[0, "factors"] == "beta" and abs(table.loc[0, "mean_ic"]) < 0.05


def test_long_short_regression_known_alpha_beta():
    dates = pd.bdate_range("2020-01-01", periods=100)
    mkt = pd.Series(np.sin(np.arange(100)) * 0.01, index=dates)
    spread = 0.002 + 0.5 * mkt
    panel = pd.DataFrame({"date": dates, "market_return_5d": mkt.to_numpy()})
    res = long_short_market_regression(spread, panel, horizon=5)
    assert res["alpha"] == pytest.approx(0.002) and res["beta"] == pytest.approx(0.5)
    assert res["r2"] == pytest.approx(1.0)
    short = long_short_market_regression(spread.iloc[:5], panel, horizon=5)
    assert np.isnan(short["alpha"])


def test_ic_vs_market_detects_timing():
    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2020-01-01", periods=300)
    mkt = rng.standard_normal(300)
    frame = pd.DataFrame({"date": np.repeat(dates, 5), "market_return_1d": np.repeat(mkt, 5)})
    frame["signal"] = frame["market_return_1d"] + rng.standard_normal(len(frame)) * 0.1
    row = ic_vs_market(frame, (1,)).iloc[0]
    assert row["timing_corr"] > 0.9 and row["pooled_ic_vs_market"] > 0.9
