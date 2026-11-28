# Verdict: ema_spread

**Mechanical verdict:** Rejected (no detectable effect). Source: `outputs/ema_spread/report.md`.

- Mean per-date 5d IC +0.0242, 95% CI [-0.0087, +0.0572], Newey-West t = 1.40 (p = 0.16).
  After Bonferroni for 10 variations, p = 1.0.
- Abnormal-return IC +0.0163 (t = 1.03). Train / test +0.0271 / +0.0213, so the sign is
  stable but the size is indistinguishable from zero.
- Mechanism test failed: bull minus bear IC = -0.0039, CI [-0.074, +0.071], p = 0.91.
- The signal is very persistent (lag-1 rank autocorrelation 0.97), so it is cheap to
  trade. That would matter only if there were an edge.

**What I believe:** the point estimate has the expected sign, but on 24 assets and 5
years there is not enough evidence to call it alpha. v1's pooled IC for this signal was
0.004 (p = 0.45), but that calculation paired rows from different dates. Correctly
aligned, the pooled IC is 0.0078 (naive p = 0.17). Source: `outputs/v1_pooled_ic_check.csv`.

**What would change my mind:** the same sign and size on a broad, survivorship-free
universe (several hundred names). That would be a new study with its own variation count.
