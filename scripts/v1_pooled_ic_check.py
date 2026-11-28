"""Reproduce the v1 pooled-IC calculation and compare it with a correctly aligned one.

v1 (research/ic_analysis.py) dropped NaNs from the pooled signal and the pooled forward
returns separately, then truncated both to the shorter length. That pairs rows from
different dates. This script recomputes v1's numbers, the aligned pooled IC with its naive
p-value, and writes outputs/v1_pooled_ic_check.csv.

    python scripts/v1_pooled_ic_check.py
"""

from __future__ import annotations

import math
import sys

import pandas as pd

from alphawave.config import REPO_ROOT, read_yaml
from alphawave.data.loaders import load_ohlcv_csv
from alphawave.features.indicators import ema, rsi
from alphawave.research.stats import normal_two_sided_p, spearman

HORIZON = 5


def _naive_p(ic: float, n: int) -> float:
    t = ic * math.sqrt((n - 2) / max(1e-12, 1 - ic * ic))
    return normal_two_sided_p(t)


def main() -> int:
    universe = read_yaml(REPO_ROOT / "configs/universe_v1.yaml")
    signals: dict[str, list[pd.Series]] = {"ema_spread": [], "rsi_midpoint": []}
    forwards = []
    for symbol in universe["symbols"]:
        close = load_ohlcv_csv(REPO_ROOT / universe["price_dir"] / f"{symbol}.csv")["close"]
        signals["ema_spread"].append((ema(close, 9) - ema(close, 21)) / ema(close, 21))
        signals["rsi_midpoint"].append(1 - (rsi(close, 14) - 50).abs() / 50)
        forwards.append(close.pct_change(HORIZON).shift(-HORIZON))
    fwd = pd.concat(forwards).reset_index(drop=True)
    rows = []
    for name, parts in signals.items():
        sig = pd.concat(parts).reset_index(drop=True)
        s_drop, f_drop = sig.dropna(), fwd.dropna()
        n = min(len(s_drop), len(f_drop))
        v1_ic = spearman(s_drop.iloc[:n].to_numpy(), f_drop.iloc[:n].to_numpy())
        mask = sig.notna() & fwd.notna()
        ic = spearman(sig[mask].to_numpy(), fwd[mask].to_numpy())
        rows.append({"signal": name, "v1_misaligned_ic": v1_ic, "v1_naive_p": _naive_p(v1_ic, n),
                     "aligned_pooled_ic": ic, "aligned_naive_p": _naive_p(ic, int(mask.sum())),
                     "n_obs": int(mask.sum())})
    table = pd.DataFrame(rows)
    out = REPO_ROOT / "outputs" / "v1_pooled_ic_check.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
