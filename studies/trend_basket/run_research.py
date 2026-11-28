"""Stage 1 on the v1 entry rule, plus an audit of the v1 event-driven backtest.

The audit re-runs the exact v1 engine and tuned parameters on the full history, then
splits the resulting equal-weight portfolio at the same date the research system uses
for its holdout, so the v1 headline Sharpe can be compared with what it does on the
final 20% of the data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from alphawave.config import load_study_config
from alphawave.data.universe import load_cached_universe
from alphawave.features.trend_rules import params_for
from alphawave.pipeline import build_panel, run_study
from alphawave.portfolio.event_backtest import run_event_backtest
from alphawave.reporting.report import ResearchReport
from alphawave.reporting.tables import to_markdown
from alphawave.research.bootstrap import bootstrap_mean_ci
from alphawave.validation.split import split_holdout

STUDY_DIR = Path(__file__).resolve().parent
V1_PERIODS_PER_YEAR = 365  # v1 annualised on calendar days because the basket mixed crypto in


def _window_stats(label: str, port: pd.Series, bench: pd.Series, trades: pd.DataFrame, n_assets: int) -> dict:
    ret, bench_ret = port.pct_change().dropna(), bench.pct_change().dropna()

    def sharpe(r: pd.Series) -> float:
        return float(r.mean() / r.std() * np.sqrt(V1_PERIODS_PER_YEAR)) if r.std() > 0 else np.nan

    tr = trades["ret_pct"].to_numpy(float) / 100.0
    years = max((port.index[-1] - port.index[0]).days / 365.25, 1e-9)
    return {
        "window": label, "start": port.index[0].date(), "end": port.index[-1].date(),
        "sharpe_v1_method": sharpe(ret), "buy_hold_sharpe": sharpe(bench_ret),
        "total_return": float(port.iloc[-1] / port.iloc[0] - 1),
        "max_drawdown": float((port / port.cummax() - 1).min()),
        "trades": len(tr), "trades_per_month": len(tr) / (years * 12),
        "mean_trade_return": float(tr.mean()) if len(tr) else np.nan,
        "trade_t_stat": float(tr.mean() / tr.std(ddof=1) * np.sqrt(len(tr))) if len(tr) > 2 else np.nan,
        # share of asset-days actually invested: the rest of each sleeve sits in cash
        "avg_exposure": float(trades["days_held"].sum() / (n_assets * (port.index[-1] - port.index[0]).days)),
    }


def audit_v1(config: dict, holdout_start: pd.Timestamp) -> pd.DataFrame:
    data = load_cached_universe(config["study"]["data"])
    sig = config["study"]["signal"]
    equities, closes, trades = [], [], []
    for asset, frame in data.extras["ohlcv_native"].items():
        result = run_event_backtest(frame, asset, params_for(asset, sig["defaults"], sig["symbol_params"]))
        equities.append(result["equity"].rename(asset))
        closes.append(frame["close"].rename(asset))
        if len(result["trades"]):
            trades.append(result["trades"])
    port = pd.concat(equities, axis=1).ffill().dropna().mean(axis=1)
    bench = (pd.concat(closes, axis=1).ffill().pct_change().mean(axis=1).fillna(0) + 1).cumprod()
    bench = bench.loc[port.index]
    all_trades = pd.concat(trades, ignore_index=True)
    rows = []
    for label, mask in (("full history (v1 headline)", slice(None)),
                        ("research window", port.index < holdout_start),
                        ("holdout (final 20%)", port.index >= holdout_start)):
        p, b = port.loc[mask], bench.loc[mask]
        entry = pd.to_datetime(all_trades["entry_date"]).dt.tz_localize(None)
        t = all_trades if label.startswith("full") else all_trades[
            (entry < holdout_start) if label.startswith("research") else (entry >= holdout_start)]
        rows.append(_window_stats(label, p, b, t, len(equities)))
    return pd.DataFrame(rows)


def entry_event_study(report: ResearchReport, panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Mean cumulative abnormal return after entry days vs all other days (research window only)."""
    rcfg = config["research"]
    research, _, _ = split_holdout(panel, rcfg["holdout_fraction"], embargo=max(rcfg["horizons"]))
    rows = []
    for h in rcfg["horizons"]:
        col = f"abnormal_return_{h}d"
        events = research[research["signal"] == 1].dropna(subset=[col])
        others = research[research["signal"] == 0][col].dropna()
        per_date = events.groupby("date")[col].mean()
        lo, hi, _ = bootstrap_mean_ci(per_date, block=h, n_boot=rcfg["bootstrap"]["n_boot"],
                                      seed=rcfg["bootstrap"]["seed"], ci=rcfg["bootstrap"]["ci"])
        rows.append({"horizon": h, "n_events": len(events), "event_dates": len(per_date),
                     "mean_car_after_entry": float(per_date.mean()), "ci_low": lo, "ci_high": hi,
                     "mean_car_other_days": float(others.mean())})
    return pd.DataFrame(rows)


def main() -> ResearchReport:
    report = run_study(STUDY_DIR)
    config = load_study_config(STUDY_DIR / "config.yaml")
    panel, _ = build_panel(STUDY_DIR, config)
    events = entry_event_study(report, panel, config)
    events.to_csv(report.outdir / "entry_event_study.csv", index=False)
    audit = audit_v1(config, pd.Timestamp(report.summary["holdout_start"]))
    audit.to_csv(report.outdir / "v1_audit.csv", index=False)
    section = ("\n## v1 event-backtest audit\n\nThe v1 engine and tuned per-symbol exits, re-run unchanged. "
               "Sharpe uses the v1 method (daily equal-weight equity, sqrt(365)). Buy-and-hold is the same "
               "24 assets equal-weighted. The holdout is NOT untouched for this study: v1 picked exits "
               "after seeing a 70/30 split whose test slice covers it.\n\n" + to_markdown(audit, 3)
               + "\n## Entry-day event study (research window)\n\nCumulative abnormal return after an entry "
               "fires, CI = date-block bootstrap of the per-date mean.\n\n" + to_markdown(events, 5))
    with open(report.outdir / "report.md", "a", encoding="utf-8") as fh:
        fh.write(section)
    return report


if __name__ == "__main__":
    out = main()
    print(f"{out.study}: {out.final_label} -> {out.outdir / 'report.md'}")
