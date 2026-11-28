"""Layered YAML configuration: repo defaults, then the study's own config.yaml."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``override`` merged into ``base`` recursively. Neither input is mutated."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level, got {type(data).__name__}")
    return data


def load_study_config(study_config_path: Path | str, config_dir: Path | str = CONFIG_DIR) -> dict[str, Any]:
    """Load ``{"study":..., "research":..., "backtest":...}`` with defaults applied."""
    config_dir = Path(config_dir)
    study = read_yaml(Path(study_config_path))
    research = deep_merge(read_yaml(config_dir / "default_research.yaml"), study.get("research", {}))
    backtest = deep_merge(read_yaml(config_dir / "default_backtest.yaml"), study.get("backtest", {}))
    meta = {k: v for k, v in study.items() if k not in ("research", "backtest")}
    if "name" not in meta:
        raise ValueError(f"{study_config_path}: study config needs a 'name'")
    if research["primary_horizon"] not in research["horizons"]:
        raise ValueError("research.primary_horizon must be one of research.horizons")
    return {"study": meta, "research": research, "backtest": backtest}
