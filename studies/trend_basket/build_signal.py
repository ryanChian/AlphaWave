"""The v1 trend-basket entry rule as a signal: 1 on a bar where the entry fires, else 0.

Uses each symbol's tuned v1 parameters (config.yaml, signal.symbol_params). A binary
signal has many ties, so per-date IC is only defined on dates where at least one asset
fires; read the IC as an event study of entry days against non-entry days.
"""

import pandas as pd

from alphawave.data.study_data import StudyData
from alphawave.features.trend_rules import add_signals, params_for


def build_signal(data: StudyData, config: dict) -> pd.DataFrame:
    cfg = config["study"]["signal"]
    rows = []
    for asset, frame in data.extras["ohlcv_native"].items():
        p = params_for(asset, cfg["defaults"], cfg.get("symbol_params"))
        fired = add_signals(frame, p)["entry_signal"].astype(float)
        rows.append(pd.DataFrame({"asset": asset, "date": fired.index, "signal": fired.to_numpy()}))
    obs = pd.concat(rows, ignore_index=True)
    return obs[obs["date"].isin(data.prices.index)].reset_index(drop=True)
