"""End-to-end: synthetic universe -> panel -> report, plus the offline demo studies."""

import json

import numpy as np
import pytest

from alphawave.config import CONFIG_DIR, deep_merge, read_yaml
from alphawave.data.panel import PanelValidationError
from alphawave.data.synthetic import make_universe, wide_to_observations
from alphawave.pipeline import run_study
from alphawave.reporting.report import generate_research_report
from alphawave.returns import assemble_panel, daily_returns


def _config(**research):
    rcfg = deep_merge(read_yaml(CONFIG_DIR / "default_research.yaml"), research)
    rcfg["bootstrap"]["n_boot"] = 100
    bcfg = read_yaml(CONFIG_DIR / "default_backtest.yaml")
    bcfg["bootstrap"]["n_boot"] = 100
    return {"study": {"name": "unit"}, "research": rcfg, "backtest": bcfg}


def _universe_panel(kappa=0.002, n_days=800):
    u = make_universe(n_assets=40, n_days=n_days, seed=3, kappa=kappa)
    obs = wide_to_observations(u.signal, u.meta)
    panel = assemble_panel(obs, u.prices, u.market)
    return panel, daily_returns(u.prices)


def test_report_finds_planted_effect_and_writes_files(tmp_path):
    panel, rets = _universe_panel()
    report = generate_research_report(panel, _config(), tmp_path, asset_returns=rets)
    assert report.verdict.label == "Promising"
    assert report.summary["mean_ic"] > 0.05
    assert report.stage2 is not None and report.final_label in ("Trading candidate", "Predictive but not tradable")
    for name in ("report.md", "summary.json", "ic_by_horizon.csv", "quantiles.csv", "stage2_folds.csv",
                 "ic_by_horizon.png", "stage2_equity.png"):
        assert (tmp_path / name).exists(), name
    payload = json.loads((tmp_path / "summary.json").read_text())
    assert payload["stage1_verdict"] == "Promising"
    assert payload["summary"]["holdout_start"] > str(panel["date"].min().date())


def test_report_rejects_noise_and_skips_stage2(tmp_path):
    panel, rets = _universe_panel(kappa=0.0)
    report = generate_research_report(panel, _config(), tmp_path, asset_returns=rets)
    assert report.verdict.label in ("Rejected", "Inconclusive")
    assert report.stage2 is None and "Not run" in (tmp_path / "report.md").read_text()


def test_report_survives_all_nan_returns_and_thin_samples(tmp_path):
    panel, _ = _universe_panel(n_days=300)
    for col in [c for c in panel.columns if c.startswith(("forward_return", "abnormal_return"))]:
        panel[col] = np.nan
    report = generate_research_report(panel, _config(), tmp_path)
    assert report.verdict.label == "Inconclusive"
    assert (tmp_path / "report.md").exists()


def test_report_blocks_invalid_panel(tmp_path):
    panel, _ = _universe_panel(n_days=300)
    with pytest.raises(PanelValidationError):
        generate_research_report(panel.drop(columns="market_return_5d"), _config(), tmp_path)


@pytest.mark.parametrize("study, expected", [
    ("demo_planted_effect", "Trading candidate"),
    ("demo_beta_trap", "Rejected"),
])
def test_demo_studies_reach_their_known_answers(tmp_path, study, expected):
    report = run_study(study, outputs_dir=tmp_path)
    assert report.final_label == expected
    assert (tmp_path / study / "report.md").exists()
