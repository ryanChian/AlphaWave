"""Continuous EMA trend signal: (EMA_fast - EMA_slow) / EMA_slow.

Computed on each asset's native series (crypto trades 7 days a week) and then sampled on
the equity calendar, so every value uses only closes up to and including that date.
"""

import pandas as pd

from alphawave.data.study_data import StudyData
from alphawave.features.indicators import ema


def build_signal(data: StudyData, config: dict) -> pd.DataFrame:
    cfg = config["study"]["signal"]
    rows = []
    for asset, frame in data.extras["ohlcv_native"].items():
        close = frame["close"]
        spread = (ema(close, cfg["fast"]) - ema(close, cfg["slow"])) / ema(close, cfg["slow"])
        spread = spread.iloc[cfg["slow"] * 3:]          # drop the EMA warm-up
        rows.append(pd.DataFrame({"asset": asset, "date": spread.index, "signal": spread.to_numpy()}))
    obs = pd.concat(rows, ignore_index=True)
    return obs[obs["date"].isin(data.prices.index)].reset_index(drop=True)
