"""Parameter tuner with overfitting guard — fractional split version.

Run: python tune.py ETH-USD
     python tune.py QQQ
"""
import itertools
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config
from backtest.engine import run_backtest
from main import load_csv

TRAIN_FRACTION   = 0.70
MIN_TRADES_TRAIN = 5

_EQUITY_GRID = {
    "STOP_LOSS":   [0.04, 0.05, 0.06],
    "TAKE_PROFIT": [0.08, 0.10, 0.12],
    "ZSCORE_EXIT": [-1.0, -1.5, -2.0],
    "RSI_MIN":     [30, 35],
    "RSI_MAX":     [65, 70],
}

_CRYPTO_GRID = {
    "STOP_LOSS":   [0.05, 0.06, 0.07],
    "TAKE_PROFIT": [0.10, 0.12, 0.15],
    "ZSCORE_EXIT": [-1.0, -1.5, -2.0],
    "RSI_MIN":     [30, 35],
    "RSI_MAX":     [65, 70],
}

GRIDS = {
    "ETH-USD":  {**_CRYPTO_GRID, "VOLUME_MULTIPLIER": [1.0, 1.05]},
    "LINK-USD": _CRYPTO_GRID,
    "QQQ":      _EQUITY_GRID,
    "IWM":      _EQUITY_GRID,
    "COIN":     _CRYPTO_GRID,
    "NVDA":     _EQUITY_GRID,
    "EEM":      _EQUITY_GRID,
    "SMH": _EQUITY_GRID,
    "APP":  _EQUITY_GRID,
    "AMAT": _EQUITY_GRID,
    "SOFI": _EQUITY_GRID,
    "CVNA": _EQUITY_GRID,
    "CELH": _EQUITY_GRID,
    "AMZN": _EQUITY_GRID,
    "TMDX": _EQUITY_GRID,
    "PODD": _EQUITY_GRID,
    "RUN": _EQUITY_GRID,
    "LMT": _EQUITY_GRID,
    "GE":  _EQUITY_GRID,
    "CAT": _EQUITY_GRID,
    "WMT": _EQUITY_GRID,
    "GS": _EQUITY_GRID,
    "MS": _EQUITY_GRID,
    "AXP": _EQUITY_GRID,
    "MCO": _EQUITY_GRID,
}

INT_PARAMS = ("EMA_FAST", "EMA_SLOW", "RSI_PERIOD", "TREND_SMA", "REGIME_SMA",
              "SLOPE_LOOKBACK", "ZSCORE_WINDOW", "VOLUME_AVG_WINDOW",
              "RSI_MIN", "RSI_MAX")


def sharpe(eq: pd.Series) -> float:
    if len(eq) < 3:
        return 0.0
    med = pd.Series(eq.index).diff().dt.total_seconds().median()
    ppy = 365.25 * 24 * 3600 / max(med, 1.0)
    d = eq.pct_change().dropna()
    return float(d.mean() / d.std() * np.sqrt(ppy)) if d.std() > 0 else 0.0


def evaluate(df, symbol, overrides):
    base = dict(config.DEFAULTS)
    base.update(config.SYMBOL_PARAMS.get(symbol, {}))
    base.update(overrides)
    for k in INT_PARAMS:
        if k in base:
            base[k] = int(base[k])
    p = SimpleNamespace(**base)
    res = run_backtest(df, symbol, p)
    eq, tr = res["equity"], res["trades"]
    return sharpe(eq), len(tr), round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 1)


def main():
    symbol = sys.argv[1] if len(sys.argv) > 1 else "ETH-USD"
    df = load_csv(f"{config.DATA_DIR}/{symbol}{config.DATA_EXT}")
    cut = int(len(df) * TRAIN_FRACTION)
    train, test = df.iloc[:cut], df.iloc[cut:]
    print(f"\n{symbol}  ({len(df)} candles)")
    print(f"  TRAIN: {train.index[0].date()} → {train.index[-1].date()} ({len(train)})")
    print(f"  TEST:  {test.index[0].date()}  → {test.index[-1].date()}  ({len(test)})\n")

    grid = GRIDS.get(symbol)
    if grid is None:
        sys.exit(f"No grid defined for {symbol} — add one to GRIDS in tune.py.")
    keys = list(grid)
    rows = []
    for combo in itertools.product(*grid.values()):
        ov = dict(zip(keys, combo))
        if "RSI_MIN" in ov and "RSI_MAX" in ov and ov["RSI_MIN"] >= ov["RSI_MAX"]:
            continue
        if "STOP_LOSS" in ov and "TAKE_PROFIT" in ov and ov["TAKE_PROFIT"] <= ov["STOP_LOSS"]:
            continue
        s, n, r = evaluate(train, symbol, ov)
        if n < MIN_TRADES_TRAIN:
            continue
        rows.append({**ov, "train_sharpe": round(s, 2), "train_n": n, "train_ret%": r})

    if not rows:
        print("No combo produced enough TRAIN trades. The signal is too rare "
              "on this data. That's a finding — don't lower the bar to hide it.")
        return

    res = pd.DataFrame(rows).sort_values("train_sharpe", ascending=False).head(5)
    te = [evaluate(test, symbol, {k: row[k] for k in keys}) for _, row in res.iterrows()]
    res = res.copy()
    res["test_sharpe"] = [round(t[0], 2) for t in te]
    res["test_n"]      = [t[1] for t in te]
    res["test_ret%"]   = [t[2] for t in te]

    print("Top 5 by TRAIN Sharpe — with unseen TEST results:\n")
    print(res.to_string(index=False))
    print("\nPICK the row where train_sharpe and test_sharpe are BOTH positive "
          "and closest together. Big gap = memorization = do not use.")


if __name__ == "__main__":
    main()