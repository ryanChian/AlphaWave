import numpy as np
import pandas as pd
import pytest

from alphawave.config import CONFIG_DIR, read_yaml
from alphawave.portfolio import (
    CostModel,
    max_drawdown,
    performance_metrics,
    run_backtest,
    sharpe_ratio,
    stage2_verdict,
    target_weights,
)

DATES = pd.bdate_range("2021-01-04", periods=4)
RETS = pd.DataFrame({"A": [0.0, 0.01, 0.02, 0.00], "B": [0.0, -0.01, 0.00, 0.01]}, index=DATES)
W = pd.DataFrame({"A": [1.0], "B": [-1.0]}, index=DATES[:1])
FREE = CostModel(0.0, 0.0, 0.0)


def test_cost_model_round_trip():
    c = CostModel(spread_bps=5, fee_bps=1, slippage_bps=2)
    assert c.round_trip_bps == pytest.approx(11.0)
    assert c.per_side_bps == pytest.approx(5.5)
    assert c.cost(2.0) == pytest.approx(2 * 5.5e-4)
    with pytest.raises(ValueError):
        CostModel(-1, 0, 0)


def test_backtest_latency_shifts_entry_by_one_day():
    same_day = run_backtest(W, RETS, latency_days=0, holding_days=1, costs=FREE).daily
    late = run_backtest(W, RETS, latency_days=1, holding_days=1, costs=FREE).daily
    assert same_day["gross"].tolist() == pytest.approx([0.0, 0.02, 0.02, -0.01])
    assert late["gross"].tolist() == pytest.approx([0.0, 0.0, 0.02, -0.01])


def test_backtest_costs_charged_on_turnover():
    daily = run_backtest(W, RETS, latency_days=1, holding_days=1, costs=CostModel(5, 1, 2)).daily
    assert daily["turnover"].tolist() == pytest.approx([0.0, 2.0, 0.0, 0.0])
    assert daily.loc[DATES[1], "cost"] == pytest.approx(2 * 5.5e-4)
    assert daily["net"].sum() == pytest.approx(0.01 - 2 * 5.5e-4)
    with pytest.raises(ValueError):
        run_backtest(W, RETS, latency_days=-1, holding_days=1, costs=FREE)


def test_holding_days_controls_rebalance():
    # rows 1 and 3 are not rebalance dates, so their (absurd) weights must be ignored
    w = pd.DataFrame({"A": [1.0, 9.0, -1.0, 9.0], "B": [-1.0, 9.0, 1.0, 9.0]}, index=DATES)
    daily = run_backtest(w, RETS, latency_days=0, holding_days=2, costs=FREE).daily
    assert daily["turnover"].tolist() == pytest.approx([2.0, 0.0, 4.0, 0.0])


def test_target_weights_long_short_and_sign():
    panel = pd.DataFrame({"date": np.repeat(DATES[:1], 10), "asset": list("abcdefghij"),
                          "signal": np.arange(10.0)})
    w = target_weights(panel, n_quantiles=5, long_short=True)
    assert w.iloc[0][["i", "j"]].tolist() == [0.5, 0.5] and w.iloc[0][["a", "b"]].tolist() == [-0.5, -0.5]
    assert w.iloc[0].sum() == pytest.approx(0.0)
    flipped = target_weights(panel, 5, long_short=False, sign=-1.0)
    assert flipped.iloc[0][["a", "b"]].tolist() == [0.5, 0.5] and flipped.iloc[0].sum() == pytest.approx(1.0)


def test_thin_dates_go_flat_instead_of_carrying_positions():
    dates = pd.bdate_range("2021-01-04", periods=2)
    panel = pd.DataFrame({"date": np.repeat(dates, 10), "asset": list("abcdefghij") * 2,
                          "signal": np.r_[np.arange(10.0), np.ones(10)]})
    w = target_weights(panel, n_quantiles=5, long_short=True)
    assert len(w) == 2 and (w.iloc[1] == 0).all()


def test_drawdown_and_sharpe_known_values():
    assert max_drawdown(pd.Series([0.10, -0.50, 0.20])) == pytest.approx(-0.5)
    assert max_drawdown(pd.Series(dtype=float)) != max_drawdown(pd.Series(dtype=float))  # NaN
    r = pd.Series([0.01, -0.01, 0.01, -0.01, 0.02])
    assert sharpe_ratio(r, 252) == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert np.isnan(sharpe_ratio(pd.Series([0.01, 0.01])))


def test_performance_metrics_flat_book_is_nan():
    daily = pd.DataFrame({"gross": 0.0, "cost": 0.0, "net": 0.0, "turnover": 0.0, "gross_exposure": 0.0},
                         index=DATES)
    assert np.isnan(performance_metrics(daily)["sharpe"])


def test_performance_metrics_values():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=500)
    net = pd.Series(0.001 + rng.standard_normal(500) * 0.005, index=idx)
    daily = pd.DataFrame({"gross": net + 1e-4, "cost": 1e-4, "net": net, "turnover": 0.2, "gross_exposure": 2.0})
    m = performance_metrics(daily, n_boot=300)
    assert m["net_edge_bps"] == pytest.approx(net.mean() * 1e4)
    assert m["edge_ci_low_bps"] < m["net_edge_bps"] < m["edge_ci_high_bps"]
    assert m["annual_turnover"] == pytest.approx(0.2 * 252)
    assert m["cost_drag_ann"] == pytest.approx(1e-4 * 252)


def test_stage2_verdict_rules():
    thresholds = read_yaml(CONFIG_DIR / "default_backtest.yaml")["thresholds"]
    folds = pd.DataFrame({"sharpe": [1.0, 0.8, 1.2, 0.5]})
    good = {"sharpe": 1.1, "edge_ci_low_bps": 0.5}
    assert stage2_verdict(folds, good, thresholds)[0] == "Trading candidate"
    label, reasons = stage2_verdict(folds, {"sharpe": 1.1, "edge_ci_low_bps": -0.1}, thresholds)
    assert label == "Predictive but not tradable" and "CI" in reasons[0]
    bad_folds = pd.DataFrame({"sharpe": [1.0, -0.8, -1.2, 0.5]})
    assert stage2_verdict(bad_folds, good, thresholds)[0] == "Predictive but not tradable"
