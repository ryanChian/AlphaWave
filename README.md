# AlphaWave

[![tests](https://github.com/ryanChian/AlphaWave/actions/workflows/tests.yml/badge.svg)](https://github.com/ryanChian/AlphaWave/actions/workflows/tests.yml)

**A two-stage quant research system. Stage 1 asks whether a signal predicts returns.
Stage 2 asks whether that prediction survives latency, transaction costs and an
untouched holdout. A config file, not the researcher, decides the verdict.**

AlphaWave started as a trend-following backtest that reported a Sharpe ratio above 2.
Version 2 is the system I built to find out whether that number meant anything. It
reproduces the old result exactly, then shows why it does not count as evidence of an
edge (see [Studies](#studies)).

## Why it exists

Most retail and student backtests fail the same way. Overlapping returns inflate
t-stats. Beta passes for alpha. Parameters get tuned on the test set. Nobody counts how
many variations were tried. Costs show up at the end, if they show up at all. AlphaWave
makes each of those mistakes hard to commit:

- every study has to pass a **panel contract** before any statistic runs;
- inference uses **Newey-West** standard errors and **date-block bootstrap** CIs;
- every signal is tested on **beta-adjusted abnormal returns**, not just raw returns;
- **Bonferroni** adjustment uses the number of variations the study admits to testing;
- the final 20% of dates is **locked away** until Stage 2;
- the **verdict is mechanical**: Rejected, Inconclusive or Promising, then
  "Predictive but not tradable" or "Trading candidate".

## The two-stage workflow

```
research_card.md  ->  load_data.py  ->  build_signal.py  ->  assemble_panel  ->  validate_panel
   (pre-register)                                            (returns, beta)     (blocks bad data)
                                                                                      |
            +-------------------- research window (first 80% of dates) --------------+
            |  Stage 1: IC by horizon / year / regime / sector, quantile spreads,
            |  alpha vs beta, chronological train/test, mechanism test, Bonferroni
            |  -> Rejected | Inconclusive | Promising
            +--------------------------------------------------------------------------+
                                  | only if Promising
            +-------------------- Stage 2 --------------------------------------------+
            |  latency-aware long/short quantile backtest, round-trip costs,
            |  expanding walk-forward on the research window, one look at the holdout
            |  -> Predictive but not tradable | Trading candidate
            +--------------------------------------------------------------------------+
```

## Methodology

| Step | What it does | Why |
|---|---|---|
| Panel contract | One row per (asset, date): `signal`, `forward_return_{h}d`, `abnormal_return_{h}d`, `market_return_{h}d` for h = 1, 5, 10, 20, plus optional sector, market cap, beta, year, regime. `validate_panel()` raises on missing columns, duplicates, infs, all-NaN signals and impossible returns. | Bad data fails loudly before it can produce a number. |
| Look-ahead heuristic | Warns if the pooled 1d IC exceeds 0.25, or if it collapses when the signal is lagged one more day. | Real daily signals rarely exceed IC 0.1. A leak decays to zero after one lag. |
| Abnormal returns | Rolling 252-day beta estimated only from data up to t. Abnormal return = sum over t+1..t+h of (daily return minus beta_t x daily market return). | Summing daily abnormal returns avoids a compounding term that makes high-beta names look like alpha. The beta-trap demo found this bug in the first version. |
| IC | Pooled Spearman IC, plus per-date cross-sectional IC with mean, IR, hit rate and a Newey-West t-stat (lags = h - 1). The per-date IC is the primary statistic. | Overlapping h-day returns share h - 1 days, so plain standard errors overstate significance. |
| Confidence intervals | Date-block bootstrap with block length = horizon. | Keeps the autocorrelation that overlapping returns create. |
| Quantiles | Per-date quintiles (ties share a bucket), mean abnormal return per bucket, long-short spread with a NW t-stat, monotonicity. | Shows whether the relationship is monotone or driven by one tail. |
| Alpha vs beta | IC on raw vs abnormal returns. IC against the market return (a timing test). Long-short spread regressed on the market with NW errors (alpha, beta, t, R-squared). Signal neutralized against beta, size and sector, then re-tested. | Four separate ways a "signal" can turn out to be market exposure. |
| Validation | Chronological train/test with a horizon-length embargo and a same-sign check. Bootstrap test of an IC difference for the study's mechanism. Bonferroni adjustment by `variations_tested`. | Out-of-sample stability, a test of the story itself, and an honest charge for every variation tried. |
| Stage 2 | Signal at close t, trade at close t + latency (default 1 day). Costs: spread + 2 x (fee + slippage) charged on turnover. Expanding walk-forward in which the trade direction is fitted only on prior data, then the holdout is evaluated once. Metrics: net edge with a bootstrap CI, Sharpe, hit rate, turnover, max drawdown. | Separates "predicts" from "makes money after you actually trade it". |

Newey-West is implemented in numpy only (no statsmodels). Each statistic has
known-answer tests, for example a hand-computed lag-1 HAC standard error of 0.625 and
White HC0 equivalence at lag 0.

## Studies

Every number below comes from `python scripts/run_study.py --all`. The table is
generated from the outputs into [STUDY_TRACKER.md](STUDY_TRACKER.md).

| Study | Data | Verdict | Key evidence |
|---|---|---|---|
| [demo_planted_effect](studies/demo_planted_effect/verdict.md) | Synthetic, 60 assets, planted effect | **Trading candidate** | 5d IC +0.0373 [+0.024, +0.051], t = 5.30; holdout net Sharpe 2.19 after 1-day latency and 11 bps round trip |
| [demo_beta_trap](studies/demo_beta_trap/verdict.md) | Synthetic, signal = beta + noise | **Rejected** | Raw IC +0.0549 (t = 2.75) but abnormal IC -0.0004 (t = -0.05); long-short beta to market 1.20 |
| [ema_spread](studies/ema_spread/verdict.md) | 24 real assets, 2021-2026 | **Rejected** | 5d IC +0.0242 [-0.009, +0.057], t = 1.40; Bonferroni p (10 variations) = 1.0 |
| [rsi_midpoint](studies/rsi_midpoint/verdict.md) | 24 real assets, 2021-2026 | **Rejected** | 5d IC -0.0151 [-0.038, +0.008], wrong sign and not significant |
| [trend_basket](studies/trend_basket/verdict.md) | 24 real assets, v1 strategy | **Inconclusive** | v1 Sharpe 2.02 reproduces, at about 10% average exposure. Entry-day 5d abnormal return CI [-0.21%, +1.44%] includes zero |

The two synthetic studies are the system's controls. One shows it finds a real effect
and correctly judges whether that effect pays for its trading. The other shows it
refuses a convincing-looking signal that is only market exposure.

![Stage 2 equity curve for the planted-effect demo: gross and net of costs, holdout shaded](docs/images/planted_effect_stage2_equity.png)

*Stage 2 on the planted-effect demo: 1-day latency, 5-day rebalance, 11 bps round-trip
costs. About 77x annual turnover costs roughly 4.3% a year. The shaded holdout was never
seen by Stage 1.*

## Repository layout

```
alphawave/            core package
  data/               panel contract + validation, loaders, synthetic universes, fetchers
  returns/            forward returns, rolling beta, abnormal returns, assemble_panel
  research/           Spearman IC, Newey-West, bootstrap, quantiles, decay, alpha vs beta
  validation/         chronological splits, mechanism test, Bonferroni
  reporting/          mechanical verdict, charts, report.md generation
  portfolio/          latency-aware backtest, cost model, metrics, walk-forward, v1 engine
  features/           indicators and the v1 trend rules
  pipeline.py         config -> load_data -> build_signal -> panel -> report
studies/<study>/      research_card.md, config.yaml, load_data.py, build_signal.py,
                      run_research.py, verdict.md   (+ studies/template/)
configs/              default_research.yaml, default_backtest.yaml, universe_v1.yaml
outputs/<study>/      report.md, summary.json, CSV tables and charts (regenerated)
research_sprints/     dated research logs
scripts/              run_study.py, build_tracker.py, fetch_data.py, scanner.py,
                      tune_trend_params.py, v1_pooled_ic_check.py
data/                 raw/ interim/ processed/ cache/ (git-ignored)
tests/                known-answer pytest suite
```

## Quickstart

```bash
git clone https://github.com/ryanChian/AlphaWave.git && cd AlphaWave
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                         # 88 tests, 97% coverage
python scripts/run_study.py demo_planted_effect  # fully offline, about 10 seconds
open outputs/demo_planted_effect/report.md
```

Real-data studies need prices. Market data is not committed:

```bash
pip install -e ".[data]"
python scripts/fetch_data.py                   # 24-asset v1 universe from Yahoo into data/raw/prices/
python scripts/run_study.py --all
python scripts/build_tracker.py                # refresh STUDY_TRACKER.md
```

To start a new idea, run `cp -r studies/template studies/my_idea`. Fill in the research
card **before** running anything, then implement `load_data` and `build_signal`.

## Development rules

1. **Pre-register.** Fill in the horizon, the expected sign and the variations already tried in the research card before the first run.
2. **Count every variation.** Each lookback, threshold or universe you try raises `variations_tested`, and Bonferroni charges for it.
3. **Never touch the holdout.** Stage 1 cannot see it, and an embargo keeps forward returns from reaching into it. If you have looked at it, say so in the verdict.
4. **The config decides.** Thresholds live in `configs/`. Change them before a run, never after you have seen the result.
5. **Numbers in docs come from runs.** Every figure in a verdict is quoted from `outputs/<study>/report.md`.
6. **Tests first for core code.** Every statistic has a known-answer test. CI runs lint, the tests with an 80% coverage floor, and the offline demo.
7. **No secrets, no data in git.** Keys go in `.env` (see `.env.example`). Prices live in git-ignored `data/`.

## Lessons learned

- **A Sharpe of 2 can be a small edge.** The v1 basket's 2.02 is real arithmetic, but it
  came from about 10% average exposure and exits tuned with the test period in view.
  The entry signal on its own shows no detectable abnormal return.
- **Pooled IC p-values lie.** Pooled over all asset-days with a naive test, the RSI signal
  has IC -0.035 at p = 5e-10. Per-date IC with Newey-West errors gives t = -1.33. The
  "significance" came from treating 30,803 overlapping, cross-correlated observations
  as independent. v1 never saw this because its pooled code had an alignment bug: it
  dropped NaNs from signals and returns separately, then truncated, which paired rows
  from different dates. The bug is reproduced in `scripts/v1_pooled_ic_check.py`.
- **Compounding makes fake alpha.** Beta-adjusting compounded 20-day returns leaves a
  beta-squared x market-squared term that rewards high-beta names. Summing daily
  abnormal returns removes it. The negative-control demo caught this.
- **Static signals have few effective observations.** A signal that barely changes
  ranks produced a t = 2.5 "alpha" from pure noise with 60 assets, even with the true
  betas. Breadth matters more than length.
- **Cost is a turnover problem.** The planted 5d effect is strong (t = 5.30), and about
  77x annual turnover still costs roughly 4.3% a year. Real signals of realistic size
  rarely survive that.

## Limitations

The real-data universe is 24 hand-picked names over five years, so it carries
survivorship and selection bias and has a thin cross-section. Crypto closes (UTC
midnight) are sampled onto the US equity calendar, which biases crypto betas toward
zero. The market proxy is an equal-weight index of the same universe. Stage 2 assumes
closing-price fills with constant-weight holding. These are reasons the real-data verdicts
lean toward Rejected and Inconclusive. They are not reasons to trust the old v1 results.
