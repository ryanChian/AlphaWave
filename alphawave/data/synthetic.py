"""Synthetic universes with a known, planted answer. Used by the demo studies and the tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SECTORS = ("tech", "financials", "health", "energy", "consumer")


@dataclass(frozen=True)
class SyntheticUniverse:
    prices: pd.DataFrame       # wide closes (date x asset)
    market: pd.Series          # market index level
    signal: pd.DataFrame       # wide signal known at each close
    meta: pd.DataFrame         # asset, sector, market_cap, size_bucket, true_beta


def _calendar(n_days: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-02", periods=n_days)


def make_universe(
    n_assets: int = 60,
    n_days: int = 1500,
    seed: int = 42,
    kappa: float = 0.0006,
    persistence: float = 0.95,
    small_cap_multiplier: float = 1.5,
    market_drift: float = 0.0003,
    market_vol: float = 0.01,
    idio_vol: float = 0.02,
    signal_on_beta: bool = False,
) -> SyntheticUniverse:
    """Daily returns: r[i,t+1] = beta_i * m[t+1] + kappa_i * z[i,t] + e[i,t+1].

    ``z`` is an AR(1) score with unit variance, observed at the close of t, so the true
    per-date IC is roughly kappa / idio_vol. Small caps get ``small_cap_multiplier`` x kappa
    (the planted mechanism) and large caps (2 - multiplier) x kappa.
    With ``signal_on_beta`` the published signal is the asset's beta plus noise and kappa is
    ignored: it predicts raw returns only because the market drifts up (a beta trap).
    """
    rng = np.random.default_rng(seed)
    assets = [f"SYN{i:03d}" for i in range(n_assets)]
    dates = _calendar(n_days)
    beta = rng.uniform(0.4, 1.8, n_assets)
    market_cap = np.exp(rng.normal(23.0, 1.2, n_assets))
    small = market_cap < np.median(market_cap)
    kappa_i = kappa * np.where(small, small_cap_multiplier, 2.0 - small_cap_multiplier)

    z = np.zeros((n_days, n_assets))
    z[0] = rng.standard_normal(n_assets)
    innov = np.sqrt(1.0 - persistence ** 2)
    for t in range(1, n_days):
        z[t] = persistence * z[t - 1] + innov * rng.standard_normal(n_assets)

    m = market_drift + market_vol * rng.standard_normal(n_days)
    eps = idio_vol * rng.standard_normal((n_days, n_assets))
    rets = beta[None, :] * m[:, None] + eps
    if not signal_on_beta:
        rets[1:] += kappa_i[None, :] * z[:-1]
    rets[0] = 0.0
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=assets)
    market = pd.Series(np.cumprod(1.0 + np.r_[0.0, m[1:]]), index=dates, name="market")

    if signal_on_beta:
        published = beta[None, :] + 0.15 * rng.standard_normal((n_days, n_assets))
    else:
        published = z
    signal = pd.DataFrame(published, index=dates, columns=assets)
    meta = pd.DataFrame({
        "asset": assets,
        "sector": [SECTORS[i % len(SECTORS)] for i in range(n_assets)],
        "market_cap": market_cap,
        "size_bucket": np.where(small, "small", "large"),
        "true_beta": beta,
    })
    return SyntheticUniverse(prices, market, signal, meta)


def wide_to_observations(signal: pd.DataFrame, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long (asset, date, signal) frame, with static per-asset columns merged in."""
    obs = signal.rename_axis(index="date", columns="asset").stack(future_stack=True).rename("signal").reset_index()
    if meta is not None:
        static = meta.drop(columns=[c for c in ("true_beta",) if c in meta.columns])
        obs = obs.merge(static, on="asset", how="left")
    return obs
