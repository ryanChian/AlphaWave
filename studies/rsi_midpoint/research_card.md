# Research card: rsi_midpoint

**Status:** closed (Rejected)
**Origin:** AlphaWave 1.0 `research/ic_analysis.py` and the v1 entry filter `RSI_MIN=35, RSI_MAX=65`.

## Hypothesis
Assets whose RSI(14) sits near 50 ("healthy momentum", neither overbought nor oversold)
outperform over the next 5 days. Signal: `1 - |RSI - 50| / 50`. Expected sign: positive.

## Mechanism
Extreme RSI readings mean-revert, so names away from the extremes avoid the reversal.
This is a weak story: it predicts that *both* tails underperform, which a monotone rank
IC can only partly capture. Recorded honestly as a v1 idea, not a strong prior.

## Pre-registered choices
- Primary horizon 5d. Variations tested: 10 (same v1 family as ema_spread).

## Data caveats
Same universe and caveats as `ema_spread` (see that card).
