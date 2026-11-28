"""Shared fixtures: small panels with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphawave.data.panel import panel_columns

HORIZONS = (1, 5, 10, 20)


def make_panel(n_assets: int = 10, n_dates: int = 300, seed: int = 0, strength: float = 0.0) -> pd.DataFrame:
    """Contract-valid panel. forward returns = strength * signal + noise (all horizons)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"A{i}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
    frame = idx.to_frame(index=False)
    frame["signal"] = rng.standard_normal(len(frame))
    for h in HORIZONS:
        noise = rng.standard_normal(len(frame)) * 0.02
        mkt = np.repeat(rng.standard_normal(n_dates) * 0.01, n_assets)
        frame[f"forward_return_{h}d"] = strength * frame["signal"] * 0.01 + noise + mkt
        frame[f"market_return_{h}d"] = mkt
        frame[f"abnormal_return_{h}d"] = frame[f"forward_return_{h}d"] - mkt
    frame["beta"] = 1.0
    frame["year"] = frame["date"].dt.year
    return frame[[*panel_columns(HORIZONS), "beta", "year"]]


@pytest.fixture
def panel() -> pd.DataFrame:
    return make_panel()


@pytest.fixture
def strong_panel() -> pd.DataFrame:
    return make_panel(n_assets=20, n_dates=400, strength=1.0)
