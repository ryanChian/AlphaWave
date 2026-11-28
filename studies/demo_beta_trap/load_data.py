"""Synthetic universe whose published signal is beta plus noise (no planted alpha)."""

from alphawave.data.study_data import StudyData
from alphawave.data.synthetic import make_universe


def load_data(config: dict) -> StudyData:
    d = config["study"]["data"]
    universe = make_universe(
        n_assets=d["n_assets"], n_days=d["n_days"], seed=d["seed"],
        market_drift=d["market_drift"], market_vol=d["market_vol"], signal_on_beta=d["signal_on_beta"],
    )
    return StudyData(prices=universe.prices, market=universe.market, meta=universe.meta,
                     extras={"signal": universe.signal})
