# AlphaWave

**A quant research system that tells you when your backtest is lying.**

AlphaWave is a two-stage research pipeline for systematic trading signals. Stage 1 tests
whether a signal predicts returns, using per-date Spearman IC, Newey-West standard errors,
block-bootstrap confidence intervals, beta-adjusted abnormal returns and Bonferroni
correction. Stage 2 tests whether the prediction survives one day of latency, round-trip
transaction costs, walk-forward evaluation and an untouched holdout. I built it to audit
my own earlier trading system, which reported a Sharpe ratio of 2.02. AlphaWave
reproduced that number exactly, then showed that it came from about 10% average exposure
and tuned exits, with no detectable edge in the entry signal itself.

## Highlights

- **Mechanical verdicts.** Thresholds in YAML decide whether a signal is Rejected,
  Inconclusive, Promising, "Predictive but not tradable" or a "Trading candidate".
- **Alpha vs beta, four ways.** Raw vs abnormal IC, a market-timing test, a long-short
  regression on the market and factor-neutralized IC. A synthetic "beta trap" with raw
  IC +0.055 is rejected because its abnormal IC is -0.0004.
- **Calibrated on a known answer.** A planted effect is recovered at t = 5.30 and earns a
  holdout net Sharpe of 2.19 after latency and 11 bps round-trip costs.
- **Statistics from scratch.** Newey-West HAC regression in numpy only, verified against
  hand-computed values. 88 known-answer tests at 97% coverage, run in GitHub Actions.
- **Found a real methodology bug.** Beta-adjusting compounded multi-day returns
  manufactures alpha for high-beta assets. Switching to cumulative daily abnormal
  returns fixed it.

## Tech stack

Python 3.10+, numpy, pandas, matplotlib, PyYAML, pytest + pytest-cov, ruff, GitHub
Actions. Optional: yfinance and Alpha Vantage for data.

## Charts

![Raw vs abnormal IC for the beta-trap demo: raw IC rises with horizon while abnormal IC stays at zero](images/beta_trap_ic_raw_vs_abnormal.png)

*The beta trap: the raw-return IC (blue, with 95% bootstrap CIs) looks like a signal. The
abnormal-return IC (orange) shows it is market exposure.*

![Stage 2 equity curve for the planted-effect demo, gross vs net of costs, holdout shaded](images/planted_effect_stage2_equity.png)

*Stage 2: a real (planted) edge after 1-day latency and transaction costs. The shaded
holdout was never seen during research.*
