"""Information coefficient: rank correlation between today's signal and future returns.

Two views are reported because they answer different questions:

* pooled IC ranks every (asset, date) observation together. It mixes cross-sectional
  and time-series information and its naive p-value is badly overstated.
* periodic IC is the cross-sectional Spearman correlation computed date by date. Its
  mean, IR and Newey-West t-stat (lags = h - 1) are the primary inference.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alphawave.data.panel import return_column
from alphawave.research.stats import newey_west_mean, spearman


def pooled_ic(panel: pd.DataFrame, return_col: str, signal_col: str = "signal") -> tuple[float, int]:
    """Spearman IC over all rows with both values present, and the row count."""
    mask = panel[signal_col].notna() & panel[return_col].notna()
    n = int(mask.sum())
    return spearman(panel.loc[mask, signal_col], panel.loc[mask, return_col]), n


def periodic_ic(
    panel: pd.DataFrame, return_col: str, min_assets: int = 5, signal_col: str = "signal"
) -> pd.Series:
    """Cross-sectional Spearman IC per date (vectorized). Dates with too few assets are dropped."""
    valid = panel.loc[
        panel[signal_col].notna() & panel[return_col].notna(), ["date", signal_col, return_col]
    ]
    if valid.empty:
        return pd.Series(dtype=float, name="ic")
    grouped = valid.groupby("date", sort=True)
    rx = grouped[signal_col].rank(method="average")
    ry = grouped[return_col].rank(method="average")
    frame = pd.DataFrame({"date": valid["date"], "rx": rx, "ry": ry})
    frame["rx"] -= frame.groupby("date")["rx"].transform("mean")
    frame["ry"] -= frame.groupby("date")["ry"].transform("mean")
    frame["xy"] = frame["rx"] * frame["ry"]
    frame["xx"] = frame["rx"] ** 2
    frame["yy"] = frame["ry"] ** 2
    sums = frame.groupby("date")[["xy", "xx", "yy"]].sum()
    counts = frame.groupby("date").size()
    denom = np.sqrt(sums["xx"] * sums["yy"])
    ic = (sums["xy"] / denom.where(denom > 0)).where(counts >= min_assets)
    return ic.dropna().rename("ic")


def summarize_ic(ic_series: pd.Series, horizon: int) -> dict[str, float]:
    """Mean IC, IR, hit rate and a Newey-West t-stat with lags = horizon - 1."""
    values = ic_series.dropna().to_numpy(dtype=float)
    n = len(values)
    if n == 0:
        return {"mean_ic": np.nan, "ic_std": np.nan, "ir": np.nan, "hit_rate": np.nan,
                "nw_t": np.nan, "nw_p": np.nan, "n_dates": 0}
    std = float(values.std(ddof=1)) if n > 1 else np.nan
    nw = newey_west_mean(values, lags=max(horizon - 1, 0))
    return {
        "mean_ic": float(values.mean()),
        "ic_std": std,
        "ir": float(values.mean() / std) if std and std > 0 else np.nan,
        "hit_rate": float((values > 0).mean()),
        "nw_t": nw.tstat[0],
        "nw_p": nw.pvalue[0],
        "n_dates": n,
    }


def ic_by_horizon(
    panel: pd.DataFrame,
    horizons: Sequence[int],
    kind: str = "forward_return",
    min_assets: int = 5,
    signal_col: str = "signal",
) -> pd.DataFrame:
    """Pooled and periodic IC statistics for every horizon."""
    rows = []
    for h in horizons:
        col = return_column(kind, h)
        ic_pool, n_obs = pooled_ic(panel, col, signal_col)
        stats = summarize_ic(periodic_ic(panel, col, min_assets, signal_col), h)
        rows.append({"horizon": h, "pooled_ic": ic_pool, "n_obs": n_obs, **stats})
    return pd.DataFrame(rows)


def ic_by_group(
    panel: pd.DataFrame, return_col: str, group_col: str, horizon: int, min_assets: int = 5
) -> pd.DataFrame:
    """IC within each value of ``group_col`` (year, sector, regime, ...)."""
    if group_col not in panel.columns or panel[group_col].isna().all():
        return pd.DataFrame()
    rows = []
    for value, sub in panel.groupby(group_col, sort=True):
        ic_pool, n_obs = pooled_ic(sub, return_col)
        stats = summarize_ic(periodic_ic(sub, return_col, min_assets), horizon)
        rows.append({group_col: value, "pooled_ic": ic_pool, "n_obs": n_obs, **stats})
    return pd.DataFrame(rows)


def pooled_ic_by_asset(panel: pd.DataFrame, return_col: str) -> pd.DataFrame:
    """Time-series IC per asset. Useful for small universes; read alongside the cross-section."""
    rows = []
    for asset, sub in panel.groupby("asset", sort=True):
        ic, n = pooled_ic(sub, return_col)
        rows.append({"asset": asset, "ic": ic, "n_obs": n})
    return pd.DataFrame(rows)
