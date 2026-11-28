"""Run a study end to end: config -> load_data -> build_signal -> panel -> report."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

from alphawave.config import REPO_ROOT, load_study_config
from alphawave.data.study_data import StudyData
from alphawave.reporting.report import ResearchReport, generate_research_report
from alphawave.returns.assemble import assemble_panel
from alphawave.returns.forward import daily_returns

__all__ = ["StudyData", "build_panel", "resolve_study", "run_study"]

STUDIES_DIR = REPO_ROOT / "studies"
OUTPUTS_DIR = REPO_ROOT / "outputs"


def _import_file(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_study(study: str | Path) -> Path:
    path = Path(study)
    if not path.is_dir():
        path = STUDIES_DIR / str(study)
    if not (path / "config.yaml").exists():
        raise FileNotFoundError(f"no study at {path} (expected config.yaml)")
    return path


def build_panel(study_dir: Path, config: dict) -> tuple[pd.DataFrame, StudyData]:
    tag = study_dir.name
    data: StudyData = _import_file(study_dir / "load_data.py", f"study_{tag}_load").load_data(config)
    observations = _import_file(study_dir / "build_signal.py", f"study_{tag}_signal").build_signal(data, config)
    if data.meta is not None:
        extra = [c for c in data.meta.columns if c != "asset" and c not in observations.columns]
        observations = observations.merge(data.meta[["asset", *extra]], on="asset", how="left")
    rcfg = config["research"]
    panel = assemble_panel(
        observations, data.prices, data.market, rcfg["horizons"],
        abnormal_method=rcfg["abnormal"]["method"],
        beta_window=rcfg["abnormal"]["beta_window"],
        beta_min_periods=rcfg["abnormal"]["beta_min_periods"],
        regime_window=rcfg["regime"]["sma_window"],
    )
    return panel, data


def run_study(study: str | Path, outputs_dir: Path | str = OUTPUTS_DIR) -> ResearchReport:
    study_dir = resolve_study(study)
    config = load_study_config(study_dir / "config.yaml")
    panel, data = build_panel(study_dir, config)
    asset_returns = daily_returns(data.prices.loc[data.prices.index.intersection(data.market.index)])
    outdir = Path(outputs_dir) / config["study"]["name"]
    return generate_research_report(panel, config, outdir, asset_returns=asset_returns)
