"""Alpha vs beta: is the signal picking winners, or just picking up market exposure?

Four checks, each one closing a different escape route:
1. IC on raw vs abnormal returns: does the effect survive removing beta x market?
2. IC vs the market return: does the signal time the market rather than rank assets?
3. Long-short return regressed on the market: is the spread itself market-exposed?
4. Signal neutralized against beta, size and sector, then IC again.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alphawave.data.panel import return_column
from alphawave.research.ic import periodic_ic, pooled_ic, summarize_ic
from alphawave.research.stats import newey_west_ols, spearman


def raw_vs_abnormal_ic(panel: pd.DataFrame, horizons: Sequence[int], min_assets: int = 5) -> pd.DataFrame:
    rows = []
    for h in horizons:
        raw = summarize_ic(periodic_ic(panel, return_column("forward_return", h), min_assets), h)
        abn = summarize_ic(periodic_ic(panel, return_column("abnormal_return", h), min_assets), h)
        retained = abn["mean_ic"] / raw["mean_ic"] if np.isfinite(raw["mean_ic"]) and raw["mean_ic"] != 0 else np.nan
        rows.append({
            "horizon": h,
            "raw_mean_ic": raw["mean_ic"], "raw_nw_t": raw["nw_t"],
            "abnormal_mean_ic": abn["mean_ic"], "abnormal_nw_t": abn["nw_t"],
            "raw_pooled_ic": pooled_ic(panel, return_column("forward_return", h))[0],
            "abnormal_pooled_ic": pooled_ic(panel, return_column("abnormal_return", h))[0],
            "retained_fraction": retained,
        })
    return pd.DataFrame(rows)


def ic_vs_market(panel: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
    """Pooled IC against the market return, and the time-series correlation between the
    cross-sectional mean signal and the market's next-h-day return (a timing test)."""
    rows = []
    for h in horizons:
        col = return_column("market_return", h)
        by_date = panel.groupby("date").agg(mean_signal=("signal", "mean"), market=(col, "first")).dropna()
        rows.append({
            "horizon": h,
            "pooled_ic_vs_market": pooled_ic(panel, col)[0],
            "timing_corr": spearman(by_date["mean_signal"].to_numpy(), by_date["market"].to_numpy()),
            "n_dates": len(by_date),
        })
    return pd.DataFrame(rows)


def long_short_market_regression(
    spread: pd.Series, panel: pd.DataFrame, horizon: int
) -> dict[str, float]:
    """Regress the per-date long-short spread on the market's h-day return (NW lags = h - 1)."""
    market = panel.groupby("date")[return_column("market_return", horizon)].first()
    joined = pd.concat([spread.rename("ls"), market.rename("mkt")], axis=1).dropna()
    if len(joined) < 10:
        return {k: np.nan for k in ("alpha", "beta", "alpha_t", "beta_t", "alpha_p", "r2")} | {"n_dates": len(joined)}
    res = newey_west_ols(joined["ls"].to_numpy(), joined["mkt"].to_numpy(), lags=max(horizon - 1, 0))
    return {
        "alpha": res.params[0], "beta": res.params[1],
        "alpha_t": res.tstat[0], "beta_t": res.tstat[1],
        "alpha_p": res.pvalue[0], "r2": res.r2, "n_dates": res.nobs,
    }


def _design(group: pd.DataFrame, factors: Sequence[str]) -> np.ndarray:
    parts = [np.ones((len(group), 1))]
    for f in factors:
        if f == "sector":
            dummies = pd.get_dummies(group["sector"], drop_first=True, dtype=float).to_numpy()
            if dummies.size:
                parts.append(dummies)
        elif f == "market_cap":
            parts.append(np.log(group["market_cap"].to_numpy(float)).reshape(-1, 1))
        else:
            parts.append(group[f].to_numpy(float).reshape(-1, 1))
    return np.hstack(parts)


def available_factors(panel: pd.DataFrame, requested: Sequence[str] = ("beta", "market_cap", "sector")) -> list[str]:
    return [f for f in requested if f in panel.columns and panel[f].notna().any()]


def neutralize_signal(panel: pd.DataFrame, factors: Sequence[str]) -> pd.Series:
    """Per-date cross-sectional residual of the signal after regressing on ``factors``."""
    out = pd.Series(np.nan, index=panel.index, name="signal_neutral")
    if not factors:
        return out
    cols = ["signal", *factors]
    for _, group in panel.dropna(subset=cols).groupby("date"):
        design = _design(group, factors)
        if len(group) <= design.shape[1] + 2:
            continue
        coef, *_ = np.linalg.lstsq(design, group["signal"].to_numpy(float), rcond=None)
        out.loc[group.index] = group["signal"].to_numpy(float) - design @ coef
    return out


def neutralized_ic(
    panel: pd.DataFrame, horizons: Sequence[int], factors: Sequence[str], min_assets: int = 5
) -> pd.DataFrame:
    neutral = panel.assign(signal_neutral=neutralize_signal(panel, factors))
    rows = []
    for h in horizons:
        col = return_column("abnormal_return", h)
        stats = summarize_ic(periodic_ic(neutral, col, min_assets, signal_col="signal_neutral"), h)
        rows.append({"horizon": h, "factors": "+".join(factors) or "none", **stats})
    return pd.DataFrame(rows)
