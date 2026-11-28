import numpy as np
import pandas as pd
import pytest

from alphawave.research.bootstrap import block_indices, bootstrap_mean_ci, bootstrap_pooled_ic_ci
from alphawave.research.decay import ic_lag_decay, signal_autocorrelation
from alphawave.research.quantiles import (
    assign_quantiles,
    monotonicity,
    quantile_returns,
    spread_summary,
)


def _ladder(n_dates=5, n_assets=10):
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    sig = np.tile(np.arange(n_assets, dtype=float), n_dates)
    return pd.DataFrame({"date": np.repeat(dates, n_assets), "asset": np.tile([f"A{i}" for i in range(n_assets)], n_dates),
                         "signal": sig, "r": sig / 100.0})


def test_assign_quantiles_equal_buckets():
    q = assign_quantiles(_ladder(), 5)
    assert q.value_counts().tolist() == [10] * 5
    assert q.iloc[:10].tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    with pytest.raises(ValueError):
        assign_quantiles(_ladder(), 1)


def test_ties_share_a_bucket_regardless_of_ticker():
    frame = _ladder(n_dates=1)
    frame["signal"] = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
    q = assign_quantiles(frame, 5)
    assert set(q[frame["signal"] == 1]) == {4.0} and set(q[frame["signal"] == 0]) == {2.0}
    assert assign_quantiles(frame.assign(signal=1.0), 5).isna().all()


def test_quantile_returns_known_spread():
    table, spread = quantile_returns(_ladder(), "r", n_quantiles=5, horizon=1)
    assert table["mean_return"].tolist() == pytest.approx([0.005, 0.025, 0.045, 0.065, 0.085])
    assert spread.tolist() == pytest.approx([0.08] * 5)
    assert monotonicity(table) == pytest.approx(1.0)
    assert spread_summary(spread, 1)["mean_spread"] == pytest.approx(0.08)


def test_quantile_returns_thin_dates_are_dropped():
    table, spread = quantile_returns(_ladder(n_assets=3), "r", n_quantiles=5, horizon=1)
    assert table.empty and spread.empty
    assert np.isnan(spread_summary(spread, 1)["mean_spread"])


def test_block_indices_shape_and_contiguity():
    rng = np.random.default_rng(0)
    idx = block_indices(23, 5, rng)
    assert len(idx) == 23 and idx.min() >= 0 and idx.max() < 23
    diffs = np.diff(idx[:5]) % 23
    assert (diffs == 1).all()
    assert len(block_indices(0, 5, rng)) == 0


def test_bootstrap_mean_ci_constant_and_coverage():
    lo, hi, draws = bootstrap_mean_ci(pd.Series([0.05] * 50), block=5, n_boot=200)
    assert lo == pytest.approx(0.05) and hi == pytest.approx(0.05) and len(draws) == 200
    rng = np.random.default_rng(1)
    lo, hi, _ = bootstrap_mean_ci(pd.Series(rng.standard_normal(2000) + 1.0), block=1, n_boot=500)
    assert lo < 1.0 < hi and hi - lo < 0.2
    assert np.isnan(bootstrap_mean_ci(pd.Series([1.0]), 1)[0])


def test_bootstrap_pooled_ic_ci_perfect_and_null(strong_panel, panel):
    ladder = _ladder(n_dates=30)
    lo, hi = bootstrap_pooled_ic_ci(ladder, "r", block=2, n_boot=100)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    lo, hi = bootstrap_pooled_ic_ci(panel, "forward_return_1d", block=1, n_boot=200)
    assert lo < 0 < hi


def test_ic_lag_decay_detects_leak_at_lag0_only():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2020-01-01", periods=200)
    frame = pd.DataFrame({"date": np.repeat(dates, 10), "asset": np.tile(list("abcdefghij"), 200)})
    frame["forward_return_1d"] = rng.standard_normal(len(frame))
    frame["signal"] = frame["forward_return_1d"]
    decay = ic_lag_decay(frame, lags=(0, 1))
    assert decay.loc[0, "mean_ic"] == pytest.approx(1.0)
    assert abs(decay.loc[1, "mean_ic"]) < 0.1


def test_signal_autocorrelation_static_vs_noise(panel):
    static = panel.assign(signal=panel["asset"].str[1:].astype(float))
    ac = signal_autocorrelation(static, lags=(1,))
    assert ac.loc[0, "rank_autocorr"] == pytest.approx(1.0)
    noisy = signal_autocorrelation(panel, lags=(1,))
    assert abs(noisy.loc[0, "rank_autocorr"]) < 0.1 and abs(noisy.loc[0, "ts_autocorr"]) < 0.1
