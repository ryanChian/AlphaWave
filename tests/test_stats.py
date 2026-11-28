import math

import numpy as np
import pytest

from alphawave.research.stats import (
    newey_west_mean,
    newey_west_ols,
    normal_two_sided_p,
    pearson,
    rank,
    spearman,
)


def test_rank_averages_ties():
    assert rank(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_spearman_known_answers():
    x = np.arange(10, dtype=float)
    assert spearman(x, x ** 3) == pytest.approx(1.0)
    assert spearman(x, -np.exp(x)) == pytest.approx(-1.0)
    # classic textbook example: d^2 sum = 2 -> rho = 1 - 6*2/(5*24) = 0.9
    assert spearman([1, 2, 3, 4, 5], [2, 1, 3, 4, 5]) == pytest.approx(0.9)


def test_spearman_handles_nan_and_degenerate_input():
    assert spearman([1, 2, np.nan, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert math.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4]))
    assert math.isnan(spearman([1, 2], [1, 2]))
    assert math.isnan(pearson([np.nan] * 5, [1, 2, 3, 4, 5]))


def test_normal_p_values():
    assert normal_two_sided_p(0.0) == pytest.approx(1.0)
    assert normal_two_sided_p(1.959964) == pytest.approx(0.05, abs=1e-6)
    assert math.isnan(normal_two_sided_p(float("nan")))


def test_newey_west_mean_lag0_is_hc0():
    # u = [-1.5, -0.5, 0.5, 1.5], sum u^2 = 5 -> se = sqrt(5) / 4
    res = newey_west_mean(np.array([1.0, 2.0, 3.0, 4.0]), lags=0)
    assert res.params[0] == pytest.approx(2.5)
    assert res.se[0] == pytest.approx(math.sqrt(5) / 4)


def test_newey_west_mean_lag1_hand_computed():
    # S = 5 + 2 * 0.5 * (0.75 - 0.25 + 0.75) = 6.25, var = 6.25 / 16 -> se = 0.625
    res = newey_west_mean(np.array([1.0, 2.0, 3.0, 4.0]), lags=1)
    assert res.se[0] == pytest.approx(0.625)
    assert res.tstat[0] == pytest.approx(4.0)


def test_newey_west_ols_recovers_exact_line():
    x = np.linspace(-1, 1, 50)
    res = newey_west_ols(0.5 + 2.0 * x, x, lags=3)
    assert res.params == pytest.approx((0.5, 2.0))
    assert res.r2 == pytest.approx(1.0)
    assert res.nobs == 50


def test_newey_west_ols_matches_white_hc0_at_lag0():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(200)
    y = 1.0 + 0.3 * x + rng.standard_normal(200) * (1 + np.abs(x))
    res = newey_west_ols(y, x, lags=0)
    X = np.column_stack([np.ones(200), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    inv = np.linalg.inv(X.T @ X)
    white = inv @ (X.T * u ** 2) @ X @ inv
    assert res.se == pytest.approx(tuple(np.sqrt(np.diag(white))))


def test_newey_west_wider_than_ols_for_autocorrelated_errors():
    rng = np.random.default_rng(2)
    e = np.convolve(rng.standard_normal(1000), np.ones(10), mode="same")
    assert newey_west_mean(e, lags=9).se[0] > newey_west_mean(e, lags=0).se[0]


def test_newey_west_edge_cases():
    with pytest.raises(ValueError):
        newey_west_mean(np.ones(5), lags=-1)
    assert math.isnan(newey_west_mean(np.array([1.0]), lags=0).params[0])
    assert math.isnan(newey_west_ols(np.arange(5.0), np.ones(5), lags=0).params[0])  # collinear
    res = newey_west_mean(np.array([1.0, np.nan, 3.0]), lags=0)
    assert res.nobs == 2 and res.params[0] == pytest.approx(2.0)
