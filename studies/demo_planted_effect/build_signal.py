"""The signal is the published score itself, known at each close."""

import pandas as pd

from alphawave.data.study_data import StudyData
from alphawave.data.synthetic import wide_to_observations


def build_signal(data: StudyData, config: dict) -> pd.DataFrame:
    return wide_to_observations(data.extras["signal"])
