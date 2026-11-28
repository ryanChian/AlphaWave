"""The cached 24-asset AlphaWave universe (equities, ETFs and two crypto assets)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from alphawave.config import REPO_ROOT, deep_merge, read_yaml
from alphawave.data.loaders import close_panel, load_ohlcv_universe
from alphawave.data.study_data import StudyData
from alphawave.returns.forward import equal_weight_market

DEFAULT_PRICE_DIR = REPO_ROOT / "data" / "raw" / "prices"


def load_cached_universe(data_cfg: dict) -> StudyData:
    """Closes on ``calendar_symbol``'s trading days, an equal-weight market built from the
    same universe, and a static sector map. ``data_cfg`` keys: symbols, calendar_symbol,
    sectors, price_dir (optional). ``universe_file`` points at a YAML holding those keys."""
    if "universe_file" in data_cfg:
        base = read_yaml(REPO_ROOT / data_cfg["universe_file"])
        data_cfg = deep_merge(base, {k: v for k, v in data_cfg.items() if k != "universe_file"})
    price_dir = Path(data_cfg.get("price_dir") or DEFAULT_PRICE_DIR)
    if not price_dir.is_absolute():
        price_dir = REPO_ROOT / price_dir
    frames = load_ohlcv_universe(data_cfg["symbols"], price_dir)
    prices = close_panel(frames, calendar_symbol=data_cfg["calendar_symbol"])
    market = equal_weight_market(prices)
    sectors = data_cfg.get("sectors", {})
    meta = pd.DataFrame({"asset": list(prices.columns),
                         "sector": [sectors.get(a, "other") for a in prices.columns]})
    aligned = {s: f.loc[f.index.intersection(prices.index)] for s, f in frames.items()}
    return StudyData(prices=prices, market=market, meta=meta, extras={"ohlcv": aligned, "ohlcv_native": frames})
