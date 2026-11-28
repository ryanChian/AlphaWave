"""Synthetic universe: fully offline, deterministic for a given seed."""

from alphawave.data.study_data import StudyData
from alphawave.data.synthetic import make_universe


def load_data(config: dict) -> StudyData:
    d = config["study"]["data"]
    universe = make_universe(
        n_assets=d["n_assets"], n_days=d["n_days"], seed=d["seed"], kappa=d["kappa"],
        persistence=d["persistence"], small_cap_multiplier=d["small_cap_multiplier"],
    )
    return StudyData(prices=universe.prices, market=universe.market, meta=universe.meta,
                     extras={"signal": universe.signal})
