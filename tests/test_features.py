import numpy as np
import pandas as pd
import pytest

from alphawave.features.indicators import crossed_above, ema, rsi, sma, zscore
from alphawave.features.trend_rules import add_signals, params_for
from alphawave.portfolio.event_backtest import run_event_backtest

IDX = pd.bdate_range("2020-01-01", periods=6)


def test_indicators_known_values():
    s = pd.Series([1.0, 2, 3, 4, 5, 6], index=IDX)
    assert sma(s, 3).iloc[2:].tolist() == pytest.approx([2, 3, 4, 5])
    assert ema(s, 1).tolist() == pytest.approx(s.tolist())
    assert ema(pd.Series([0.0, 3.0]), 2).iloc[1] == pytest.approx(2.0)  # alpha = 2/3
    assert rsi(s, 3).iloc[-1] == pytest.approx(100.0)
    assert rsi(-s, 3).iloc[-1] == pytest.approx(0.0)
    assert zscore(pd.Series([1.0, 2, 3]), 3).iloc[-1] == pytest.approx(1 / np.std([1, 2, 3]))
    fast, slow = pd.Series([1.0, 1, 3, 3]), pd.Series([2.0, 2, 2, 2])
    assert crossed_above(fast, slow).tolist() == [False, False, True, False]


def test_params_for_merges_without_mutating():
    defaults = {"EMA_FAST": 9.0, "TAKE_PROFIT": 0.1}
    p = params_for("X", defaults, {"X": {"TAKE_PROFIT": 0.2}}, {"EMA_FAST": 5})
    assert p.TAKE_PROFIT == 0.2 and p.EMA_FAST == 5 and isinstance(p.EMA_FAST, int)
    assert defaults == {"EMA_FAST": 9.0, "TAKE_PROFIT": 0.1}


def test_event_backtest_runs_and_respects_next_bar_execution():
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.bdate_range("2019-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(0.001 + rng.standard_normal(n) * 0.01))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1e6}, index=idx)
    from alphawave.config import REPO_ROOT, load_study_config

    sig = load_study_config(REPO_ROOT / "studies/trend_basket/config.yaml")["study"]["signal"]
    p = params_for("QQQ", sig["defaults"], sig["symbol_params"])
    signals = add_signals(df, p)
    result = run_event_backtest(df, "SYN", p)
    assert len(result["equity"]) == n
    if len(result["trades"]):
        first_entry = result["trades"]["entry_date"].iloc[0]
        first_signal = signals.index[signals["entry_signal"]][0]
        assert first_entry > first_signal
