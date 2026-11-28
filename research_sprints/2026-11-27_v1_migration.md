# Sprint: AlphaWave 1.0 to 2.0 migration (2026-11-27)

**Goal:** move every v1 idea into a study with a pre-registered card, re-judge each one
with the same mechanical rules, and find out what the v1 "Sharpe over 2" actually was.

**Studies touched:** ema_spread, rsi_midpoint, trend_basket (migrated);
demo_planted_effect, demo_beta_trap (new calibration studies).

**What we learned** (numbers from `outputs/<study>/report.md`)
- The v1 headline Sharpe of 2.02 reproduces exactly with the v1 engine. It comes with
  about 10% average exposure, and the entry rule alone shows no detectable abnormal
  return (5d CAR CI [-0.21%, +1.44%]).
- Neither continuous v1 signal survives proper inference. EMA spread: IC +0.0242, t = 1.40.
  RSI midpoint: IC -0.0151, t = -1.33. A naive pooled test calls RSI significant
  (IC -0.035, p = 5e-10), and v1's own pooled code paired rows from different dates
  (`scripts/v1_pooled_ic_check.py`).
- Beta-adjusting compounded multi-day returns manufactures fake alpha in high-beta names.
  The system now uses cumulative daily abnormal returns.
- The pipeline recovers a planted effect (IC +0.0373, t = 5.30) and rejects a pure beta
  signal (raw IC +0.0549, abnormal -0.0004).

**Decisions**
- Stop retuning the trend basket. Paper-trade it forward as the only clean holdout.
- No new signal goes to Stage 2 without a Promising Stage 1 on a broader universe.

**Next sprint:** build a survivorship-free universe of several hundred US equities, then
test short-term reversal and a volatility-scaled EMA spread (see the STUDY_TRACKER backlog).
