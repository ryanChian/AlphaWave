"""Round-trip transaction cost model."""

from __future__ import annotations

from dataclasses import dataclass

BPS = 1e-4


@dataclass(frozen=True)
class CostModel:
    """Costs in basis points. The quoted spread is paid once per round trip (half on the way
    in, half on the way out); fees and slippage are paid on each side."""

    spread_bps: float = 5.0
    fee_bps: float = 1.0
    slippage_bps: float = 2.0

    def __post_init__(self) -> None:
        if min(self.spread_bps, self.fee_bps, self.slippage_bps) < 0:
            raise ValueError("costs must be non-negative")

    @property
    def round_trip_bps(self) -> float:
        return self.spread_bps + 2.0 * (self.fee_bps + self.slippage_bps)

    @property
    def per_side_bps(self) -> float:
        return self.round_trip_bps / 2.0

    def cost(self, turnover: float) -> float:
        """Return drag for trading ``turnover`` (sum of |weight change|, one-way)."""
        return turnover * self.per_side_bps * BPS

    @classmethod
    def from_config(cls, costs: dict) -> CostModel:
        return cls(float(costs["spread_bps"]), float(costs["fee_bps"]), float(costs["slippage_bps"]))
