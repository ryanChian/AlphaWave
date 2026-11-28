"""RSI 'healthy momentum' signal from v1: 1 - |RSI - 50| / 50 (peaks at RSI 50)."""

import pandas as pd

from alphawave.data.study_data import StudyData
from alphawave.features.indicators import rsi


def build_signal(data: StudyData, config: dict) -> pd.DataFrame:
    period = config["study"]["signal"]["period"]
    rows = []
    for asset, frame in data.extras["ohlcv_native"].items():
        value = 1.0 - (rsi(frame["close"], period) - 50.0).abs() / 50.0
        value = value.iloc[period * 3:]
        rows.append(pd.DataFrame({"asset": asset, "date": value.index, "signal": value.to_numpy()}))
    obs = pd.concat(rows, ignore_index=True)
    return obs[obs["date"].isin(data.prices.index)].reset_index(drop=True)
