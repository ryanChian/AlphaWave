# Study tracker

Every idea gets a study folder, a pre-registered research card and a mechanical verdict.
The table is regenerated from `outputs/*/summary.json` by `python scripts/build_tracker.py`;
do not edit it by hand.

<!-- AUTO:START -->
| Study | Signal | Verdict | Horizon | Mean IC [95% CI] | NW t | Variations | Bonferroni p |
|---|---|---|---|---|---|---|---|
| [demo_beta_trap](studies/demo_beta_trap/) | Demo: a beta signal disguised as alpha (synthetic) | **Rejected** | 20d | +0.0549 [+0.012, +0.091] | 2.75 | 1 | 0.00601 |
| [demo_planted_effect](studies/demo_planted_effect/) | Demo: planted small-cap persistence effect (synthetic) | **Trading candidate** | 5d | +0.0373 [+0.024, +0.051] | 5.30 | 1 | 1.16e-07 |
| [ema_spread](studies/ema_spread/) | EMA(9) - EMA(21) trend spread on the v1 universe | **Rejected** | 5d | +0.0242 [-0.009, +0.057] | 1.40 | 10 | 1 |
| [rsi_midpoint](studies/rsi_midpoint/) | RSI(14) 'healthy momentum' (distance from 50) on the v1 universe | **Rejected** | 5d | -0.0151 [-0.038, +0.008] | -1.33 | 10 | 1 |
| [trend_basket](studies/trend_basket/) | v1 trend basket: EMA cross + RSI/regime filters, per-symbol tuned exits | **Inconclusive** | 10d | +0.0218 [-0.010, +0.051] | 1.39 | 100 | 1 |
<!-- AUTO:END -->

## Verdict scale

| Stage | Verdict | Meaning |
|---|---|---|
| 1 | Rejected | No detectable effect, the wrong sign, or the effect is beta rather than alpha |
| 1 | Inconclusive | Too little data, or some but not all checks pass |
| 1 | Promising | Significant after Bonferroni, large enough, survives abnormal returns and the OOS split |
| 2 | Predictive but not tradable | Promising, but fails latency + costs, walk-forward or the holdout |
| 2 | Trading candidate | Passes the holdout with a positive net-edge CI and stable walk-forward folds |

## Idea backlog (not yet studied)

| Idea | Why it might work | First test |
|---|---|---|
| Short-term reversal (-5d return) | Liquidity provision; well documented in equities | Rank IC at 1d and 5d on a broad, survivorship-free universe |
| Volatility-scaled EMA spread | Raw spread mixes trend strength with volatility | Re-run ema_spread with spread / ATR; counts as a variation |
| Crypto funding-rate carry | Perpetual funding pays the side against the crowd | Needs exchange funding data; time-series IC per coin |
