# Research card: trend_basket

**Status:** closed for now (Inconclusive). Live scanner kept for paper trading only.
**Origin:** AlphaWave 1.0 `main.py`, `config.py`, `tune.py`, `scanner.py`
(commits "Sharpe 1.94", "SHARPE OVER 2").

## Hypothesis
Days when the v1 entry rule fires (EMA9 crosses above EMA21, RSI 35-65, close above
both the 50 and 200 SMA) are followed by above-market returns over 10 days. v1 reported
an equal-weight portfolio Sharpe of about 2.0 using per-symbol tuned exits.

## What this study tests
1. Stage 1 on the entry rule itself as a 0/1 signal (per-date IC is defined only on
   dates where at least one asset fires), plus an entry-day event study of cumulative
   abnormal returns.
2. An audit of the v1 event-driven backtest: same engine, same tuned exits, split at the
   research system's holdout date.

## Honest accounting
- Variations tested: 100 (tune.py evaluates up to 162 exit combinations per symbol, and
  the entry mode was iterated across commits). This is a floor, not an exact count.
- The holdout is **not** untouched here: v1 chose exits after viewing a 70/30 split
  whose test slice covers the final 20% of the data.
- Same universe caveats as `ema_spread`.
