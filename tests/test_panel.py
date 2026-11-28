import numpy as np
import pandas as pd
import pytest

from alphawave.data.panel import (
    PanelValidationError,
    lookahead_warnings,
    panel_columns,
    validate_panel,
)


def test_panel_columns_contract():
    cols = panel_columns((1, 5))
    assert cols[:3] == ["asset", "date", "signal"]
    assert "abnormal_return_5d" in cols and "market_return_1d" in cols and len(cols) == 9


def test_valid_panel_passes(panel):
    report = validate_panel(panel)
    assert report.n_assets == 10 and report.n_dates == 300 and report.n_obs == 3000
    assert report.warnings == ()


def test_missing_column_blocks(panel):
    with pytest.raises(PanelValidationError, match="missing required columns"):
        validate_panel(panel.drop(columns="abnormal_return_5d"))


def test_duplicates_inf_and_bad_dates_all_reported(panel):
    bad = pd.concat([panel, panel.iloc[:3]])
    bad.loc[bad.index[0], "signal"] = np.inf
    with pytest.raises(PanelValidationError) as err:
        validate_panel(bad)
    assert any("duplicate" in i for i in err.value.issues)
    bad2 = panel.assign(date=panel["date"].astype(str))
    with pytest.raises(PanelValidationError, match="datetime64"):
        validate_panel(bad2)


def test_all_nan_signal_and_impossible_returns_block(panel):
    with pytest.raises(PanelValidationError, match="entirely NaN"):
        validate_panel(panel.assign(signal=np.nan))
    with pytest.raises(PanelValidationError, match="<= -100%"):
        validate_panel(panel.assign(forward_return_1d=-1.5))
    with pytest.raises(PanelValidationError, match="empty"):
        validate_panel(panel.iloc[:0])


def test_lookahead_heuristic_flags_a_leak(panel):
    leaked = panel.assign(signal=panel["forward_return_1d"])
    warnings = lookahead_warnings(leaked)
    assert len(warnings) == 2
    assert "exceeds" in warnings[0] and "lagged one day" in warnings[1]
    assert validate_panel(leaked).warnings  # surfaced, not fatal


def test_lookahead_heuristic_quiet_on_honest_signal(panel):
    assert lookahead_warnings(panel) == []
    assert lookahead_warnings(panel.drop(columns="forward_return_1d")) == []
