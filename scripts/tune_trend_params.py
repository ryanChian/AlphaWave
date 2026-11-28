"""v1 exit-parameter tuner for one symbol, with a chronological 70/30 overfitting guard.

    python scripts/tune_trend_params.py ETH-USD

Every combination printed here is a variation tested. If you adopt one, raise
research.variations_tested in studies/trend_basket/config.yaml accordingly.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from alphawave.config import REPO_ROOT, load_study_config
from alphawave.data.loaders import load_ohlcv_csv
from alphawave.features.trend_rules import params_for
from alphawave.portfolio.event_backtest import run_event_backtest

TRAIN_FRACTION = 0.70
MIN_TRADES_TRAIN = 5
CRYPTO = {"ETH-USD", "LINK-USD", "COIN"}
EQUITY_GRID = {"STOP_LOSS": [0.04, 0.05, 0.06], "TAKE_PROFIT": [0.08, 0.10, 0.12],
               "ZSCORE_EXIT": [-1.0, -1.5, -2.0], "RSI_MIN": [30, 35], "RSI_MAX": [65, 70]}
CRYPTO_GRID = {**EQUITY_GRID, "STOP_LOSS": [0.05, 0.06, 0.07], "TAKE_PROFIT": [0.10, 0.12, 0.15]}


def sharpe(eq: pd.Series) -> float:
    if len(eq) < 3:
        return 0.0
    med = pd.Series(eq.index).diff().dt.total_seconds().median()
    ppy = 365.25 * 24 * 3600 / max(med, 1.0)
    d = eq.pct_change().dropna()
    return float(d.mean() / d.std() * np.sqrt(ppy)) if d.std() > 0 else 0.0


def evaluate(df: pd.DataFrame, symbol: str, sig: dict, overrides: dict) -> tuple[float, int, float]:
    res = run_event_backtest(df, symbol, params_for(symbol, sig["defaults"], sig["symbol_params"], overrides))
    eq, tr = res["equity"], res["trades"]
    return sharpe(eq), len(tr), round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 1)


def main() -> int:
    symbol = sys.argv[1] if len(sys.argv) > 1 else "ETH-USD"
    sig = load_study_config(REPO_ROOT / "studies/trend_basket/config.yaml")["study"]["signal"]
    df = load_ohlcv_csv(REPO_ROOT / "data/raw/prices" / f"{symbol}.csv")
    cut = int(len(df) * TRAIN_FRACTION)
    train, test = df.iloc[:cut], df.iloc[cut:]
    grid = CRYPTO_GRID if symbol in CRYPTO else EQUITY_GRID
    keys, rows = list(grid), []
    for combo in itertools.product(*grid.values()):
        ov = dict(zip(keys, combo, strict=True))
        if ov["RSI_MIN"] >= ov["RSI_MAX"] or ov["TAKE_PROFIT"] <= ov["STOP_LOSS"]:
            continue
        s, n, r = evaluate(train, symbol, sig, ov)
        if n >= MIN_TRADES_TRAIN:
            rows.append({**ov, "train_sharpe": round(s, 2), "train_n": n, "train_ret%": r})
    print(f"{symbol}: {len(rows)} combinations evaluated (count them as variations tested)")
    if not rows:
        print("No combination produced enough train trades. That is a finding; do not lower the bar.")
        return 0
    top = pd.DataFrame(rows).sort_values("train_sharpe", ascending=False).head(5)
    tests = [evaluate(test, symbol, sig, {k: row[k] for k in keys}) for _, row in top.iterrows()]
    top = top.assign(test_sharpe=[round(t[0], 2) for t in tests], test_n=[t[1] for t in tests],
                     **{"test_ret%": [t[2] for t in tests]})
    print(top.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
