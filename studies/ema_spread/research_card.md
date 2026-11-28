# Research card: ema_spread

**Status:** closed (Rejected)
**Origin:** AlphaWave 1.0 `research/ic_analysis.py` ("Continuous Signals and IC" commit).

## Hypothesis
The continuous EMA trend spread `(EMA9 - EMA21) / EMA21` ranks assets by near-term
outperformance: higher spread, higher 5-day return. Expected sign: positive.

## Mechanism
Time-series momentum: slow diffusion of information and trend-following flows keep
recent winners rising for days to weeks. If that is the driver, the effect should be
stronger in bull regimes (mechanism test: bull IC > bear IC).

## Pre-registered choices
- Primary horizon 5d; horizons 1/5/10/20 reported.
- Variations tested: 10 (v1 tried 2 signal families x 5 horizons before this study existed).
- Abnormal returns: beta-adjusted against an equal-weight index of the same 24 assets.

## Data caveats
- 24 hand-picked names (19 stocks, 3 ETFs, 2 crypto): survivorship and selection bias.
- ~5 years of daily data (2021-06 to 2026-06), last 20% reserved as a holdout.
- Crypto closes are UTC midnight; equities close 4pm ET. Sampling crypto on the equity
  calendar mismatches the windows by a few hours and biases crypto betas toward zero.
- Small cross-section (about 24 assets per date) makes per-date IC noisy.
