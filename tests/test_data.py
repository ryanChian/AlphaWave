import numpy as np
import pandas as pd
import pytest

from alphawave.data.clean import clean
from alphawave.data.loaders import DataError, close_panel, load_ohlcv_csv, load_ohlcv_universe
from alphawave.data.synthetic import make_universe, wide_to_observations
from alphawave.data.universe import load_cached_universe


def _write(path, n=150, start="2021-01-01", freq="D", close=None):
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    c = close if close is not None else np.linspace(10, 20, n)
    df = pd.DataFrame({"Date": idx, "Open": c, "High": c, "Low": c, "Close": c, "Adj Close": c, "Volume": 1.0})
    df.to_csv(path, index=False)
    return path


def test_load_ohlcv_csv_normalises(tmp_path):
    df = load_ohlcv_csv(_write(tmp_path / "X.csv"))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.tz is None and df.index.is_monotonic_increasing and len(df) == 150


@pytest.mark.parametrize("kwargs, message", [
    ({"n": 50}, "only 50 rows"),
    ({"close": np.r_[np.linspace(10, 20, 149), -1.0]}, "non-positive"),
])
def test_load_ohlcv_csv_rejects_bad_files(tmp_path, kwargs, message):
    with pytest.raises(DataError, match=message):
        load_ohlcv_csv(_write(tmp_path / "X.csv", **kwargs))
    with pytest.raises(DataError, match="not found"):
        load_ohlcv_csv(tmp_path / "missing.csv")


def test_close_panel_uses_calendar_symbol(tmp_path):
    _write(tmp_path / "EQ.csv", n=150, freq="B")
    _write(tmp_path / "CR.csv", n=210, freq="D")
    frames = load_ohlcv_universe(["EQ", "CR"], tmp_path)
    wide = close_panel(frames, calendar_symbol="EQ")
    assert len(wide) == 150 and wide.index.dayofweek.max() <= 4
    assert wide.notna().all().all()


def test_load_cached_universe(tmp_path):
    _write(tmp_path / "EQ.csv", n=150, freq="B")
    _write(tmp_path / "CR.csv", n=210, freq="D")
    data = load_cached_universe({"symbols": ["EQ", "CR"], "calendar_symbol": "EQ",
                                 "price_dir": str(tmp_path), "sectors": {"EQ": "etf"}})
    assert data.meta.set_index("asset")["sector"].to_dict() == {"EQ": "etf", "CR": "other"}
    assert data.market.index.equals(data.prices.index)


def test_clean_drops_bad_rows():
    idx = pd.to_datetime(["2021-01-02", "2021-01-01", "2021-01-01", "2021-01-03"])
    raw = pd.DataFrame({"Open": [1, 1, 2, 1], "High": 1, "Low": 1, "Close": [1, 1, 2, np.nan],
                        "Volume": [0, 1, 1, 1]}, index=idx)
    out = clean(raw)
    assert len(out) == 1 and out["close"].iloc[0] == 2  # keeps last duplicate, drops 0-volume and NaN


def test_synthetic_universe_shapes_and_beta_trap():
    u = make_universe(n_assets=8, n_days=50, seed=1)
    assert u.prices.shape == (50, 8) and u.signal.shape == (50, 8)
    assert set(u.meta["size_bucket"]) == {"small", "large"}
    trap = make_universe(n_assets=8, n_days=50, seed=1, signal_on_beta=True)
    assert np.corrcoef(trap.signal.mean(), trap.meta["true_beta"])[0, 1] > 0.9
    obs = wide_to_observations(u.signal, u.meta)
    assert len(obs) == 400 and "true_beta" not in obs.columns and "sector" in obs.columns
