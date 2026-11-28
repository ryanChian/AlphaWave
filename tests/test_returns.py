import numpy as np
import pandas as pd
import pytest

from alphawave.data.panel import validate_panel
from alphawave.returns import (
    assemble_panel,
    beta_adjusted,
    daily_returns,
    equal_weight_market,
    forward_returns,
    forward_sum,
    market_adjusted,
    rolling_beta,
)

DATES = pd.bdate_range("2021-01-01", periods=6)


def test_forward_returns_known_values():
    prices = pd.Series([100.0, 110.0, 121.0, 133.1], index=DATES[:4])
    fwd = forward_returns(prices, 2)
    assert fwd.iloc[0] == pytest.approx(0.21)
    assert fwd.iloc[1] == pytest.approx(0.21)
    assert fwd.iloc[2:].isna().all()
    with pytest.raises(ValueError):
        forward_returns(prices, 0)


def test_daily_returns_and_forward_sum():
    prices = pd.Series([100.0, 110.0, 99.0, 99.0], index=DATES[:4])
    daily = daily_returns(prices)
    assert daily.iloc[1:].tolist() == pytest.approx([0.10, -0.10, 0.0])
    # stamped at t: sum of returns t+1..t+2
    assert forward_sum(daily, 2).iloc[0] == pytest.approx(0.0)
    assert forward_sum(daily, 2).iloc[1] == pytest.approx(-0.10)
    assert forward_sum(daily, 2).iloc[2:].isna().all()


def test_equal_weight_market_averages_daily_returns():
    prices = pd.DataFrame({"a": [100.0, 110.0], "b": [100.0, 90.0]}, index=DATES[:2])
    assert equal_weight_market(prices).tolist() == pytest.approx([1.0, 1.0])


def test_market_and_beta_adjusted():
    fwd = pd.DataFrame({"a": [0.05, 0.02]}, index=DATES[:2])
    mkt = pd.Series([0.03, -0.01], index=DATES[:2])
    assert market_adjusted(fwd, mkt)["a"].tolist() == pytest.approx([0.02, 0.03])
    beta = pd.DataFrame({"a": [2.0, 0.5]}, index=DATES[:2])
    assert beta_adjusted(fwd, mkt, beta)["a"].tolist() == pytest.approx([-0.01, 0.025])


def test_rolling_beta_exact_and_point_in_time():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=120)
    m = pd.Series(rng.standard_normal(120) * 0.01, index=idx)
    assets = pd.DataFrame({"two": 2 * m, "half": 0.5 * m + 0.001}, index=idx)
    beta = rolling_beta(assets, m, window=60, min_periods=30)
    assert beta["two"].iloc[29:].to_numpy() == pytest.approx(2.0)
    assert beta["half"].iloc[-1] == pytest.approx(0.5)
    assert beta.iloc[:29].isna().all().all()
    # changing the future must not change today's beta
    shocked = assets.copy()
    shocked.iloc[80:] *= -5
    assert rolling_beta(shocked, m, 60, 30)["two"].iloc[79] == pytest.approx(beta["two"].iloc[79])
    with pytest.raises(ValueError):
        rolling_beta(assets, m, window=10, min_periods=20)


def _toy_inputs():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(3)
    m_ret = rng.standard_normal(300) * 0.01
    market = pd.Series(np.cumprod(1 + m_ret), index=idx)
    prices = pd.DataFrame({
        "hi": 100 * np.cumprod(1 + 1.5 * m_ret),
        "lo": 100 * np.cumprod(1 + 0.5 * m_ret),
        "mid": 100 * np.cumprod(1 + 1.0 * m_ret + rng.standard_normal(300) * 0.001),
    }, index=idx)
    obs = prices.rename_axis(index="date", columns="asset").stack(future_stack=True).rename("signal").reset_index()
    obs["sector"] = "x"
    return obs, prices, market


def test_assemble_panel_contract_and_values():
    obs, prices, market = _toy_inputs()
    panel = assemble_panel(obs, prices, market, horizons=(1, 5), beta_window=60, beta_min_periods=30,
                           regime_window=50)
    validate_panel(panel, horizons=(1, 5))
    row = panel[(panel["asset"] == "hi") & (panel["date"] == prices.index[100])].iloc[0]
    assert row["forward_return_5d"] == pytest.approx(prices["hi"].iloc[105] / prices["hi"].iloc[100] - 1)
    assert row["market_return_5d"] == pytest.approx(market.iloc[105] / market.iloc[100] - 1)
    assert row["beta"] == pytest.approx(1.5)
    # a pure beta asset has zero cumulative abnormal return once beta is known
    assert row["abnormal_return_5d"] == pytest.approx(0.0, abs=1e-12)
    assert set(panel["regime"].dropna()) <= {"bull", "bear"}
    assert {"sector", "year"} <= set(panel.columns)


def test_assemble_panel_market_adjusted_and_bad_inputs():
    obs, prices, market = _toy_inputs()
    panel = assemble_panel(obs, prices, market, horizons=(1,), abnormal_method="market_adjusted")
    row = panel[(panel["asset"] == "lo") & (panel["date"] == prices.index[10])].iloc[0]
    expected = prices["lo"].iloc[11] / prices["lo"].iloc[10] - 1 - (market.iloc[11] / market.iloc[10] - 1)
    assert row["abnormal_return_1d"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        assemble_panel(obs, prices, market, abnormal_method="capm")
    with pytest.raises(ValueError):
        assemble_panel(obs.drop(columns="signal"), prices, market)
