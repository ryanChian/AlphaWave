"""Return a StudyData: wide closes, a market index level on the same calendar, optional meta."""

from alphawave.data.study_data import StudyData


def load_data(config: dict) -> StudyData:
    raise NotImplementedError("load prices and a market series here")
