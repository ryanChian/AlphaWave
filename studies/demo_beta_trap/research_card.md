# Research card: demo_beta_trap

**Status:** demo / negative-control study (synthetic data, known answer: no alpha)

## Hypothesis (deliberately wrong)
"High-signal assets outperform over 20 days." The signal is the asset's true beta
plus noise, and the market drifts up at about 20% a year, so high-signal assets do
earn more raw return. None of it is alpha.

## Why this study exists
The most common way a cross-sectional signal fools its author is by loading on the
market. This is the negative control for the alpha-vs-beta checks: raw IC should be
positive, abnormal (beta-adjusted) IC should be about zero, and the verdict should be
Rejected for the right reason.

## Pre-registered choices
- Primary horizon: 20 days. Expected sign: positive. Variations tested: 1.

## Data
60 synthetic assets x 1,500 business days, seed 7, betas uniform on [0.4, 1.8].
