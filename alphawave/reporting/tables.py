"""Markdown and number formatting without extra dependencies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a"
        return f"{value:,.{digits}f}"
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    return str(value)


LABEL_COLUMNS = frozenset({"year", "horizon", "lag", "fold", "quantile"})


def to_markdown(frame: pd.DataFrame, digits: int = 4) -> str:
    if frame is None or frame.empty:
        return "_no data_\n"
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    labels = [c in LABEL_COLUMNS for c in frame.columns]
    rows = ["| " + " | ".join(str(v) if is_label else fmt(v, digits) for v, is_label in zip(row, labels, strict=True))
            + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, sep, *rows]) + "\n"
