"""Return a long DataFrame with columns asset, date, signal.

The signal on row (asset, date) may only use information available at the close of date.
"""

import pandas as pd

from alphawave.data.study_data import StudyData


def build_signal(data: StudyData, config: dict) -> pd.DataFrame:
    raise NotImplementedError("build the signal here")
