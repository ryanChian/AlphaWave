"""How fast does the signal's information decay, and how fast does the signal itself turn over?"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alphawave.research.ic import periodic_ic, summarize_ic


def ic_lag_decay(
    panel: pd.DataFrame, lags: Sequence[int] = (0, 1, 2, 5, 10, 20), min_assets: int = 5
) -> pd.DataFrame:
    """Mean per-date IC of the signal lagged k days against the 1-day forward return.

    The lag-1 value is what a strategy that trades one day late would capture, so this
    table is the research-stage preview of the Stage 2 latency penalty.
    """
    ordered = panel.sort_values(["asset", "date"])
    rows = []
    for k in lags:
        lagged = ordered.assign(signal_lag=ordered.groupby("asset", sort=False)["signal"].shift(k))
        ic = periodic_ic(lagged, "forward_return_1d", min_assets, signal_col="signal_lag")
        stats = summarize_ic(ic, horizon=1)
        rows.append({"lag": k, "mean_ic": stats["mean_ic"], "nw_t": stats["nw_t"], "n_dates": stats["n_dates"]})
    return pd.DataFrame(rows)


def signal_autocorrelation(
    panel: pd.DataFrame, lags: Sequence[int] = (1, 5, 10, 20), min_assets: int = 5
) -> pd.DataFrame:
    """Signal persistence at each lag.

    ``rank_autocorr``: mean cross-sectional Spearman between signal_t and signal_{t-k}
    (1 - rank_autocorr is roughly the fraction of the book that turns over).
    ``ts_autocorr``: mean per-asset time-series autocorrelation.
    """
    ordered = panel.sort_values(["asset", "date"])
    rows = []
    for k in lags:
        prior = ordered.groupby("asset", sort=False)["signal"].shift(k)
        frame = ordered[["asset", "date", "signal"]].assign(prior=prior)
        cs = periodic_ic(frame.rename(columns={"prior": "ret"}), "ret", min_assets)
        ts = frame.groupby("asset")[["signal", "prior"]].apply(
            lambda g: g["signal"].corr(g["prior"]) if g.dropna().shape[0] > 2 else np.nan
        )
        rows.append({
            "lag": k,
            "rank_autocorr": float(cs.mean()) if len(cs) else np.nan,
            "ts_autocorr": float(ts.mean()) if ts.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)
