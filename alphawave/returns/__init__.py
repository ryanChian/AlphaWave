"""Forward, market and abnormal returns, and panel assembly."""

from alphawave.returns.abnormal import beta_adjusted, market_adjusted, rolling_beta
from alphawave.returns.assemble import assemble_panel
from alphawave.returns.forward import (
    daily_returns,
    equal_weight_market,
    forward_returns,
    forward_sum,
)

__all__ = [
    "assemble_panel",
    "beta_adjusted",
    "daily_returns",
    "equal_weight_market",
    "forward_returns",
    "forward_sum",
    "market_adjusted",
    "rolling_beta",
]
