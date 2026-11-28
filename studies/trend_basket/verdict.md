# Verdict: trend_basket

**Mechanical verdict:** Inconclusive (insufficient sample: 149 entry dates < 250).
Source: `outputs/trend_basket/report.md`.

**The entry signal**
- Per-date 10d IC +0.0218, CI [-0.0100, +0.0507], t = 1.39; Bonferroni p (100 variations) = 1.0.
- Event study, research window: mean 5d cumulative abnormal return after an entry
  +0.66%, CI [-0.21%, +1.44%]; 10d +0.39%, CI [-1.06%, +1.72%]. Both intervals include zero.

**The v1 backtest audit** (same engine, same tuned exits)

| Window | v1-method Sharpe | Buy-and-hold Sharpe | Trades | Avg. exposure |
|---|---|---|---|---|
| Full history (v1 headline) | 2.02 | 0.94 | 259 | 10.5% |
| Research window | 1.68 | 0.91 | 187 | 9.7% |
| Final 20% | 3.29 | 1.19 | 72 | 13.7% |

**What I believe**
- The v1 Sharpe of 2.02 reproduces exactly, so the old code was not buggy.
- It is earned with about 10% average exposure. Total return was 31.9% over five years,
  in a period when equal-weight buy-and-hold of the same names had a Sharpe of 0.94.
  A high Sharpe at low exposure is not the same as a large edge.
- The entry rule shows no detectable abnormal return. Whatever drives the trade-level
  results lives in the tuned exits or in market direction, and those exits were chosen
  with the final 20% in view. The strong final-20% Sharpe is therefore not
  out-of-sample evidence.

**Next step:** paper-trade the scanner from today forward, without retuning. That is
the only clean holdout left. Re-run this study after 12 months.
