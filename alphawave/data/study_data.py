"""The container a study's load_data() returns."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StudyData:
    prices: pd.DataFrame                 # wide closes (date x asset)
    market: pd.Series                    # market index level on the same calendar
    meta: pd.DataFrame | None = None     # optional static per-asset columns (asset, sector, ...)
    extras: dict | None = None           # anything else build_signal needs (e.g. OHLCV frames)
