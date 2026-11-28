# Research card: demo_planted_effect

**Status:** demo / calibration study (synthetic data, known answer)

## Hypothesis
A persistent per-asset score `z` (AR(1), phi = 0.95) predicts the next day's return.
The effect is planted at 6 bps per unit of `z` per day, 1.5x in small caps and 0.5x
in large caps, against 2% daily idiosyncratic volatility, so the true daily per-date
IC is about 0.03.

## Why this study exists
It is the system's calibration check. If the pipeline cannot recover an effect we
planted, its verdicts on real data mean nothing. It also shows the full Stage 1 to
Stage 2 path end to end without network access.

## Pre-registered choices
- Primary horizon: 5 days. Expected sign: positive.
- Mechanism test: small-cap IC > large-cap IC.
- Variations tested: 1 (no search over parameters).
- Kill criteria: the standard verdict thresholds in `configs/default_research.yaml`.

## Data
60 synthetic assets x 1,500 business days, seed 42, market factor with heterogeneous
betas (0.4 to 1.8), five sectors, log-normal market caps.
