"""generate_research_report: the single entry point that turns a panel into a verdict."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from alphawave.data.panel import ValidationReport, return_column, validate_panel
from alphawave.portfolio.walk_forward import Stage2Result, run_stage2
from alphawave.reporting import charts
from alphawave.reporting.markdown import render_report
from alphawave.reporting.verdict import PROMISING, Verdict, stage1_verdict
from alphawave.research.alpha_beta import (
    available_factors,
    ic_vs_market,
    long_short_market_regression,
    neutralized_ic,
    raw_vs_abnormal_ic,
)
from alphawave.research.bootstrap import bootstrap_mean_ci, bootstrap_pooled_ic_ci
from alphawave.research.decay import ic_lag_decay, signal_autocorrelation
from alphawave.research.ic import ic_by_group, ic_by_horizon, periodic_ic
from alphawave.research.quantiles import monotonicity, quantile_returns, spread_summary
from alphawave.validation.mechanism import bootstrap_ic_difference
from alphawave.validation.multiple_testing import bonferroni, bonferroni_alpha
from alphawave.validation.split import split_holdout, train_test_ic


@dataclass(frozen=True)
class ResearchReport:
    study: str
    verdict: Verdict
    final_label: str
    summary: dict
    tables: dict = field(default_factory=dict)
    validation: ValidationReport | None = None
    stage2: Stage2Result | None = None
    outdir: Path | None = None


def _horizon_table(panel: pd.DataFrame, rcfg: dict) -> pd.DataFrame:
    horizons, min_assets, boot = rcfg["horizons"], rcfg["samples"]["min_assets_per_date"], rcfg["bootstrap"]
    raw = ic_by_horizon(panel, horizons, "forward_return", min_assets)
    abn = ic_by_horizon(panel, horizons, "abnormal_return", min_assets)
    rows = []
    for (_, r), (_, a) in zip(raw.iterrows(), abn.iterrows(), strict=True):
        h = int(r["horizon"])
        col = return_column("forward_return", h)
        lo, hi, _ = bootstrap_mean_ci(periodic_ic(panel, col, min_assets), block=h,
                                      n_boot=boot["n_boot"], seed=boot["seed"], ci=boot["ci"])
        plo, phi = bootstrap_pooled_ic_ci(panel, col, block=h, n_boot=boot["n_boot"],
                                          seed=boot["seed"], ci=boot["ci"])
        rows.append({
            "horizon": h, "raw_mean_ic": r["mean_ic"], "ci_low": lo, "ci_high": hi,
            "ir": r["ir"], "hit_rate": r["hit_rate"], "nw_t": r["nw_t"], "nw_p": r["nw_p"],
            "pooled_ic": r["pooled_ic"], "pooled_ci_low": plo, "pooled_ci_high": phi,
            "abnormal_mean_ic": a["mean_ic"], "abnormal_nw_t": a["nw_t"], "abnormal_nw_p": a["nw_p"],
            "n_dates": int(r["n_dates"]), "n_obs": int(r["n_obs"]),
        })
    return pd.DataFrame(rows)


def _group_tables(panel: pd.DataFrame, rcfg: dict) -> dict[str, pd.DataFrame]:
    h = rcfg["primary_horizon"]
    col = return_column("abnormal_return", h)
    min_assets = rcfg["samples"]["min_assets_per_date"]
    out = {}
    for group in ("year", "regime", "sector"):
        table = ic_by_group(panel, col, group, h, min_assets)
        if not table.empty:
            out[f"ic_by_{group}"] = table
    return out


def _mechanism(panel: pd.DataFrame, rcfg: dict) -> pd.DataFrame:
    spec = rcfg.get("mechanism")
    if not spec:
        return pd.DataFrame()
    h, min_assets, boot = rcfg["primary_horizon"], rcfg["samples"]["min_assets_per_date"], rcfg["bootstrap"]
    col = return_column("abnormal_return", h)
    group = spec["group_col"]
    ic_a = periodic_ic(panel[panel[group] == spec["a"]], col, min_assets)
    ic_b = periodic_ic(panel[panel[group] == spec["b"]], col, min_assets)
    result = bootstrap_ic_difference(ic_a, ic_b, block=h, n_boot=boot["n_boot"], seed=boot["seed"], ci=boot["ci"])
    return pd.DataFrame([{"hypothesis": spec.get("hypothesis", ""), "group": group,
                          "a": spec["a"], "b": spec["b"], **result}])


def _primary_summary(panel, horizon_table, train_test, rcfg, n_tests) -> dict:
    h = rcfg["primary_horizon"]
    row = horizon_table.set_index("horizon").loc[h]
    per_date = panel.dropna(subset=["signal", return_column("forward_return", h)]).groupby("date").size()
    return {
        "primary_horizon": h,
        "n_obs": int(row["n_obs"]),
        "n_dates": int(row["n_dates"]),
        "n_assets": int(panel["asset"].nunique()),
        "mean_assets_per_date": float(per_date.mean()) if len(per_date) else 0.0,
        "mean_ic": float(row["raw_mean_ic"]),
        "ci_low": float(row["ci_low"]), "ci_high": float(row["ci_high"]),
        "ir": float(row["ir"]), "hit_rate": float(row["hit_rate"]),
        "nw_t": float(row["nw_t"]), "nw_p": float(row["nw_p"]),
        "pooled_ic": float(row["pooled_ic"]),
        "variations_tested": n_tests,
        "bonferroni_alpha": bonferroni_alpha(rcfg["verdict"]["alpha"], n_tests),
        "adj_p": bonferroni(float(row["nw_p"]), n_tests),
        "abnormal_mean_ic": float(row["abnormal_mean_ic"]),
        "abnormal_nw_t": float(row["abnormal_nw_t"]),
        "abnormal_adj_p": bonferroni(float(row["abnormal_nw_p"]), n_tests),
        "oos_same_sign": bool(train_test["same_sign"]),
        "train_mean_ic": float(train_test["train_mean_ic"]),
        "test_mean_ic": float(train_test["test_mean_ic"]),
    }


def _research_tables(panel: pd.DataFrame, rcfg: dict) -> dict[str, pd.DataFrame]:
    h, min_assets = rcfg["primary_horizon"], rcfg["samples"]["min_assets_per_date"]
    horizons, n_q = rcfg["horizons"], rcfg["quantiles"]
    q_abn, spread_abn = quantile_returns(panel, return_column("abnormal_return", h), n_q, h, min_assets)
    _, spread_raw = quantile_returns(panel, return_column("forward_return", h), n_q, h, min_assets)
    ls_reg = long_short_market_regression(spread_raw, panel, h)
    tables = {
        "ic_by_horizon": _horizon_table(panel, rcfg),
        "quantiles": q_abn,
        "long_short": pd.DataFrame([{"leg": "abnormal", **spread_summary(spread_abn, h),
                                     "monotonicity": monotonicity(q_abn)},
                                    {"leg": "raw", **spread_summary(spread_raw, h), "monotonicity": np.nan}]),
        "long_short_regression": pd.DataFrame([ls_reg]),
        "raw_vs_abnormal": raw_vs_abnormal_ic(panel, horizons, min_assets),
        "ic_vs_market": ic_vs_market(panel, horizons),
        "neutralized_ic": neutralized_ic(panel, horizons, available_factors(panel), min_assets),
        "lag_decay": ic_lag_decay(panel, min_assets=min_assets),
        "autocorrelation": signal_autocorrelation(panel, min_assets=min_assets),
        "mechanism": _mechanism(panel, rcfg),
        **_group_tables(panel, rcfg),
    }
    return tables


def _write_charts(tables, panel, rcfg, outdir: Path, stage2: Stage2Result | None) -> list[str]:
    h, min_assets = rcfg["primary_horizon"], rcfg["samples"]["min_assets_per_date"]
    made = []
    if tables["ic_by_horizon"]["raw_mean_ic"].notna().any():
        charts.ic_by_horizon_chart(tables["ic_by_horizon"], outdir / "ic_by_horizon.png", "Mean IC by horizon")
        made.append("ic_by_horizon.png")
        raw = periodic_ic(panel, return_column("forward_return", h), min_assets)
        abn = periodic_ic(panel, return_column("abnormal_return", h), min_assets)
        charts.cumulative_ic_chart(raw, abn, outdir / "cumulative_ic.png", f"Cumulative {h}d IC")
        made.append("cumulative_ic.png")
    if not tables["quantiles"].empty:
        charts.quantile_chart(tables["quantiles"], outdir / "quantiles.png", f"{h}d abnormal return by signal quantile")
        made.append("quantiles.png")
    if tables["lag_decay"]["mean_ic"].notna().any():
        charts.lag_decay_chart(tables["lag_decay"], outdir / "lag_decay.png", "IC decay as the signal ages")
        made.append("lag_decay.png")
    if "ic_by_year" in tables and tables["ic_by_year"]["mean_ic"].notna().any():
        charts.group_ic_chart(tables["ic_by_year"], "year", outdir / "ic_by_year.png", f"{h}d abnormal IC by year")
        made.append("ic_by_year.png")
    if stage2 is not None:
        charts.equity_chart(stage2.daily, stage2.holdout_start, outdir / "stage2_equity.png",
                            "Stage 2: long-short, latency-aware, after costs")
        made.append("stage2_equity.png")
    return made


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    return str(value)


def _clean_json(obj):
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def generate_research_report(
    panel: pd.DataFrame,
    config: dict,
    outdir: Path | str,
    asset_returns: pd.DataFrame | None = None,
) -> ResearchReport:
    """Validate, split off the holdout, run Stage 1, decide, optionally run Stage 2, write files.

    ``config`` is the merged dict from ``alphawave.config.load_study_config``. Stage 2 runs only
    when Stage 1 says Promising and ``asset_returns`` (daily, date x asset) is supplied.
    """
    rcfg, bcfg, meta = config["research"], config["backtest"], config["study"]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    validation = validate_panel(panel, rcfg["horizons"], rcfg.get("lookahead"))
    research_panel, _, holdout_start = split_holdout(panel, rcfg["holdout_fraction"],
                                                     embargo=max(rcfg["horizons"]))
    h = rcfg["primary_horizon"]
    tables = _research_tables(research_panel, rcfg)
    train_test = train_test_ic(research_panel, return_column("forward_return", h), h,
                               rcfg["train_fraction"], rcfg["samples"]["min_assets_per_date"])
    tables["train_test"] = pd.DataFrame([train_test])
    n_tests = int(rcfg.get("variations_tested", 1))
    summary = _primary_summary(research_panel, tables["ic_by_horizon"], train_test, rcfg, n_tests)
    summary["holdout_start"] = holdout_start
    summary["lookahead_warnings"] = list(validation.warnings)
    verdict = stage1_verdict(summary, rcfg)

    stage2 = None
    final_label = verdict.label
    if verdict.label == PROMISING and asset_returns is not None and meta.get("stage2", True):
        stage2 = run_stage2(panel, asset_returns, holdout_start, rcfg, bcfg)
        final_label = stage2.verdict
        tables["stage2_folds"] = stage2.folds
        tables["stage2_summary"] = pd.DataFrame([
            {"window": "research (walk-forward)", **stage2.research},
            {"window": "holdout", **stage2.holdout},
        ])

    for name, table in tables.items():
        if isinstance(table, pd.DataFrame) and not table.empty:
            table.to_csv(outdir / f"{name}.csv", index=False)
    chart_files = _write_charts(tables, research_panel, rcfg, outdir, stage2)
    payload = {"study": meta["name"], "stage1_verdict": verdict.label, "final_verdict": final_label,
               "reasons": list(verdict.reasons) + (list(stage2.reasons) if stage2 else []),
               "summary": summary, "checks": verdict.checks}
    (outdir / "summary.json").write_text(json.dumps(_clean_json(payload), indent=2, default=_json_default))

    report = ResearchReport(meta["name"], verdict, final_label, summary, tables, validation, stage2, outdir)
    (outdir / "report.md").write_text(render_report(report, config, chart_files))
    return report
