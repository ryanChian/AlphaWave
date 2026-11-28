# Verdict: demo_beta_trap

**Mechanical verdict:** Rejected, for the right reason. Source: `outputs/demo_beta_trap/report.md`.

**What the system found**
- Raw 20d IC +0.0549, CI [+0.012, +0.091], t = 2.75: on raw returns it looks like a signal.
- Abnormal-return IC -0.0004 (t = -0.05). The verdict engine rejects it as market exposure.
- The raw long-short spread regressed on the market: beta 1.20 (t = 25.6), alpha
  -0.0022 (t = -1.02), R-squared 0.82. Nearly all of the spread is the market.

**Lessons this demo taught the system (kept in the record on purpose)**
1. The first version beta-adjusted *compounded* 20-day returns. Compounding adds a
   beta-squared x market-squared term, which looks like alpha for high-beta names. Abnormal
   returns are now cumulative sums of daily abnormal returns (event-study CAR).
2. With 60 assets and seed 7, the abnormal IC came out at t = 2.5 even when computed
   with the *true* betas. A near-static signal has few effective observations, and
   Newey-West with h-1 lags is overconfident for it. The demo now uses 150 assets.
   The market drift was then raised from 0.0008 to 0.0012 a day so the raw IC is clearly
   significant. Both changes were made to make the demo illustrate the trap. Neither was
   made to change a verdict on real data.
3. After neutralizing the signal against *estimated* beta, a small IC remains (5d: +0.0088,
   t = 2.24). It is beta estimation error, not alpha: the residual signal still ranks by
   true beta minus estimated beta. This is why the verdict keys on abnormal-return IC and
   reports neutralization as supporting evidence only.
