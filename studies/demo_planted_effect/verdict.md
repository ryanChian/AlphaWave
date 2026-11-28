# Verdict: demo_planted_effect

**Mechanical verdict:** Trading candidate (Stage 1: Promising). Source: `outputs/demo_planted_effect/report.md`.

**What the system found**
- Mean per-date 5d IC +0.0373, 95% bootstrap CI [+0.0236, +0.0510], Newey-West t = 5.30.
- Abnormal-return IC is the same (+0.0373, t = 5.16): the planted effect is alpha, as built.
- Train / test IC +0.0421 / +0.0284, same sign. Quantile spread is monotone.
- Mechanism test recovered the planted small-cap tilt: small minus large IC = +0.052,
  CI [+0.023, +0.081], p = 0.001.
- Stage 2 (1-day latency, 11 bps round trip, 5-day rebalance): holdout net Sharpe 2.19,
  net edge 11.25 bps/day with CI [2.58, 19.83]. Walk-forward fold Sharpes 2.66, 1.23,
  2.35, 0.17: all positive, but fold 4 shows how much a real edge can wobble.

**What I believe:** the pipeline recovers a known effect, attributes it correctly and
does not invent a tradable edge out of costs. This is the calibration baseline.

**Caveat:** about 77x annual turnover costs 4.3% a year here. On real data with real
spreads this is the first thing that would kill a signal of this size.
