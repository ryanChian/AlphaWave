"""Performance metrics for a daily net-return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphawave.research.bootstrap import bootstrap_mean_ci


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the compounded equity curve (a negative number)."""
    if returns.empty:
        return float("nan")
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def sharpe_ratio(returns: pd.Series, annualization: int = 252) -> float:
    values = returns.dropna()
    std = values.std(ddof=1)
    if len(values) < 2 or not np.isfinite(std) or std == 0:
        return float("nan")
    return float(values.mean() / std * np.sqrt(annualization))


def performance_metrics(
    daily: pd.DataFrame,
    annualization: int = 252,
    block: int = 5,
    n_boot: int = 1000,
    seed: int = 11,
    ci: float = 0.95,
) -> dict[str, float]:
    """Net edge (with a block-bootstrap CI), Sharpe, hit rate, turnover and drawdown."""
    if daily.empty or daily["gross_exposure"].sum() == 0:
        keys = ("net_edge_bps", "edge_ci_low_bps", "edge_ci_high_bps", "ann_return", "ann_vol",
                "sharpe", "gross_sharpe", "hit_rate", "annual_turnover", "cost_drag_ann", "max_drawdown")
        return {k: float("nan") for k in keys} | {"n_days": len(daily)}
    active = daily[daily["gross_exposure"] > 0]
    net = active["net"]
    lo, hi, _ = bootstrap_mean_ci(net, block=block, n_boot=n_boot, seed=seed, ci=ci)
    traded = net[net != 0]
    return {
        "net_edge_bps": float(net.mean() * 1e4),
        "edge_ci_low_bps": lo * 1e4,
        "edge_ci_high_bps": hi * 1e4,
        "ann_return": float(net.mean() * annualization),
        "ann_vol": float(net.std(ddof=1) * np.sqrt(annualization)),
        "sharpe": sharpe_ratio(net, annualization),
        "gross_sharpe": sharpe_ratio(active["gross"], annualization),
        "hit_rate": float((traded > 0).mean()) if len(traded) else float("nan"),
        "annual_turnover": float(active["turnover"].mean() * annualization),
        "cost_drag_ann": float(active["cost"].mean() * annualization),
        "max_drawdown": max_drawdown(net),
        "n_days": int(len(active)),
    }
