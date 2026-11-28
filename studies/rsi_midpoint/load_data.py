"""Cached daily prices for the AlphaWave 1.0 universe (run scripts/fetch_data.py to refresh)."""

from alphawave.data.study_data import StudyData
from alphawave.data.universe import load_cached_universe


def load_data(config: dict) -> StudyData:
    return load_cached_universe(config["study"]["data"])
