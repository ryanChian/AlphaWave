"""Static PNG charts for study reports. One axis per chart, thin marks, recessive grid."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES_1 = "#257de0"   # raw / gross
SERIES_2 = "#f47230"   # abnormal / net
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
HOLDOUT_FILL = "#f2f2f2"


def _style(ax: plt.Axes, title: str, ylabel: str, xlabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.axhline(0, color="#999999", linewidth=0.8)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def ic_by_horizon_chart(table: pd.DataFrame, path: Path, title: str) -> Path:
    """Mean per-date IC on raw and abnormal returns by horizon, raw with its bootstrap CI."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(table))
    width = 0.36
    raw_err = np.vstack([table["raw_mean_ic"] - table["ci_low"], table["ci_high"] - table["raw_mean_ic"]])
    ax.bar(x - width / 2 - 0.01, table["raw_mean_ic"], width, color=SERIES_1, label="Raw return",
           yerr=np.abs(raw_err), error_kw={"elinewidth": 1, "ecolor": TEXT_2, "capsize": 2})
    ax.bar(x + width / 2 + 0.01, table["abnormal_mean_ic"], width, color=SERIES_2, label="Abnormal return")
    ax.set_xticks(x, [f"{h}d" for h in table["horizon"]])
    _style(ax, title, "Mean per-date IC", "Forward horizon")
    ax.legend(frameon=False, fontsize=8, loc="best")
    return _save(fig, path)


def cumulative_ic_chart(raw: pd.Series, abnormal: pd.Series, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(raw.index, raw.cumsum(), color=SERIES_1, linewidth=2, label="Raw return")
    ax.plot(abnormal.index, abnormal.cumsum(), color=SERIES_2, linewidth=2, label="Abnormal return")
    _style(ax, title, "Cumulative per-date IC")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return _save(fig, path)


def quantile_chart(table: pd.DataFrame, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bps = table["mean_return"] * 1e4
    ax.bar(np.arange(len(bps)), bps, color=SERIES_1, width=0.6)
    ax.set_xticks(np.arange(len(bps)), table["quantile"].astype(int).astype(str))
    for xi, value in zip(range(len(bps)), bps, strict=True):
        ax.annotate(f"{value:+.1f}", (xi, value), ha="center", va="bottom" if value >= 0 else "top",
                    fontsize=8, color=TEXT, xytext=(0, 2 if value >= 0 else -2), textcoords="offset points")
    _style(ax, title, "Mean abnormal return (bps)", "Signal quantile (1 = lowest)")
    return _save(fig, path)


def lag_decay_chart(table: pd.DataFrame, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(table["lag"], table["mean_ic"], color=SERIES_1, linewidth=2, marker="o", markersize=5)
    _style(ax, title, "Mean per-date IC vs 1d return", "Signal lag (days)")
    return _save(fig, path)


def group_ic_chart(table: pd.DataFrame, group_col: str, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(table))
    ax.bar(x, table["mean_ic"], color=SERIES_1, width=0.6)
    ax.set_xticks(x, table[group_col].astype(str))
    _style(ax, title, "Mean per-date IC", group_col.capitalize())
    return _save(fig, path)


def equity_chart(daily: pd.DataFrame, holdout_start: pd.Timestamp, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    active = daily[daily["gross_exposure"].cumsum() > 0]
    gross = (1 + active["gross"]).cumprod() - 1
    net = (1 + active["net"]).cumprod() - 1
    ax.axvspan(holdout_start, active.index.max(), color=HOLDOUT_FILL, zorder=0)
    ax.text(holdout_start, 1.0, "  holdout", transform=ax.get_xaxis_transform(), va="top",
            fontsize=8, color=TEXT_2)
    ax.plot(gross.index, gross * 100, color=SERIES_1, linewidth=2, label="Gross")
    ax.plot(net.index, net * 100, color=SERIES_2, linewidth=2, label="Net of costs")
    _style(ax, title, "Cumulative return (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return _save(fig, path)
