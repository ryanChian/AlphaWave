# Verdict: rsi_midpoint

**Mechanical verdict:** Rejected (no detectable effect). Source: `outputs/rsi_midpoint/report.md`.

- Mean per-date 5d IC -0.0151, 95% CI [-0.0378, +0.0078], t = -1.33. The point estimate is
  the *opposite* sign to the hypothesis. Bonferroni p (10 variations) = 1.0.
- Abnormal IC -0.0191 (t = -1.57). Train / test -0.0013 / -0.0323.

**Why the naive test disagrees:** pooled over all asset-days, the correctly aligned IC is
-0.035 with a naive p of 5e-10 (`outputs/v1_pooled_ic_check.csv`). That test treats
30,803 overlapping, cross-correlated observations as independent. The per-date Newey-West
test above is the one to trust.

**What I believe:** the "healthy RSI" filter in v1 was not adding predictive value. If
anything, names near RSI 50 did slightly *worse* than names at the extremes. That is not
significant either, and it should not be promoted to a new hypothesis without fresh data.
