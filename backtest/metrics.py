# backtest/metrics.py
import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ANNUALIZATION, INITIAL_CAPITAL


def equity_metrics(equity: pd.Series) -> dict:
    """
    equity: daily portfolio equity curve (dollar value), indexed by date.
    """
    equity = equity.dropna()
    rets = equity.pct_change().dropna()

    n_days = len(rets)
    if n_days < 2:
        raise ValueError("Equity curve too short to compute metrics.")

    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    years = n_days / ANNUALIZATION
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1

    ann_vol = rets.std() * np.sqrt(ANNUALIZATION)
    sharpe = (rets.mean() / rets.std()) * np.sqrt(ANNUALIZATION) if rets.std() > 0 else np.nan

    downside = rets[rets < 0]
    sortino = (rets.mean() / downside.std()) * np.sqrt(ANNUALIZATION) if len(downside) > 1 else np.nan

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()

    underwater = drawdown < 0
    longest_uw = 0
    current = 0
    for flag in underwater:
        current = current + 1 if flag else 0
        longest_uw = max(longest_uw, current)

    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "longest_underwater_days": longest_uw,
        "calmar": calmar,
        "n_days": n_days,
    }


def trade_metrics(trades: pd.DataFrame) -> dict:
    """
    trades: one row per closed trade with columns:
      ticker, direction (+1/-1), entry_date, exit_date,
      entry_price, exit_price, size, pnl, exit_reason
    """
    if trades.empty:
        return {"n_trades": 0}

    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]

    gross_win = wins["pnl"].sum()
    gross_loss = abs(losses["pnl"].sum())

    hold_days = (
        pd.to_datetime(trades["exit_date"]) - pd.to_datetime(trades["entry_date"])
    ).dt.days

    exit_breakdown = trades["exit_reason"].value_counts(normalize=True).to_dict()

    return {
        "n_trades": len(trades),
        "hit_rate": len(wins) / len(trades),
        "avg_win": wins["pnl"].mean() if len(wins) else 0.0,
        "avg_loss": losses["pnl"].mean() if len(losses) else 0.0,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else np.inf,
        "avg_hold_days": hold_days.mean(),
        "exit_reason_pct": exit_breakdown,
        "avg_pnl_per_trade": trades["pnl"].mean(),
        "trades_per_year": len(trades) / max((hold_days.sum() / 365), 1e-9)
        if len(trades) else 0,
    }


def turnover_metrics(positions: pd.DataFrame) -> dict:
    """
    positions: daily DataFrame of position sizes (signed leverage units).
    """
    daily_turnover = positions.diff().abs().sum(axis=1)
    return {
        "avg_daily_turnover": daily_turnover.mean(),
        "annual_turnover": daily_turnover.mean() * ANNUALIZATION,
        "avg_gross_exposure": positions.abs().sum(axis=1).mean(),
    }


def full_report(equity: pd.Series, trades: pd.DataFrame,
                positions: pd.DataFrame = None, costs_total: float = None) -> dict:
    report = {}
    report.update(equity_metrics(equity))
    report.update(trade_metrics(trades))
    if positions is not None:
        report.update(turnover_metrics(positions))
    if costs_total is not None:
        report["total_costs"] = costs_total
        report["costs_pct_of_capital"] = costs_total / INITIAL_CAPITAL
    return report


def print_report(report: dict):
    pct_keys = {"total_return", "cagr", "annualized_vol", "max_drawdown",
                "hit_rate", "costs_pct_of_capital"}
    print("\n" + "=" * 46)
    print("BACKTEST PERFORMANCE REPORT")
    print("=" * 46)
    for k, v in report.items():
        if isinstance(v, dict):
            print(f"{k}:")
            for kk, vv in v.items():
                print(f"   {kk}: {vv:.1%}")
        elif k in pct_keys:
            print(f"{k:<28}{v:>12.2%}")
        elif isinstance(v, (int, np.integer)):
            print(f"{k:<28}{v:>12d}")
        else:
            print(f"{k:<28}{v:>12.3f}")
    print("=" * 46)


def annual_returns(equity: pd.Series) -> pd.DataFrame:
    """
    Breaks down performance year by year.
    Shows exactly when the strategy made and lost money.
    """
    equity = equity.dropna()

    results = []
    for year in equity.index.year.unique():
        year_eq = equity[equity.index.year == year]
        if len(year_eq) < 2:
            continue

        start  = year_eq.iloc[0]
        end    = year_eq.iloc[-1]
        ret    = (end / start) - 1

        rolling_max = year_eq.cummax()
        dd          = (year_eq - rolling_max) / rolling_max
        max_dd      = dd.min()

        daily_rets  = year_eq.pct_change().dropna()
        vol         = daily_rets.std() * np.sqrt(ANNUALIZATION)
        sharpe      = (daily_rets.mean() / daily_rets.std()) * np.sqrt(ANNUALIZATION) if daily_rets.std() > 0 else np.nan

        results.append({
            "year":     year,
            "return":   ret,
            "vol":      vol,
            "sharpe":   sharpe,
            "max_dd":   max_dd,
            "start_eq": start,
            "end_eq":   end
        })

    df = pd.DataFrame(results).set_index("year")
    return df


def print_annual_returns(equity: pd.Series):
    """
    Prints a clean year by year performance table.
    """
    df = annual_returns(equity)

    print("\n" + "=" * 70)
    print("  YEAR BY YEAR PERFORMANCE")
    print("=" * 70)
    print(f"  {'Year':<6} {'Return':>10} {'Vol':>8} {'Sharpe':>8} {'Max DD':>10} {'End Equity':>12}")
    print("-" * 70)

    for year, row in df.iterrows():
        flag = " <--" if row["return"] < -0.10 else ""
        print(f"  {year:<6} "
              f"{row['return']*100:>9.1f}% "
              f"{row['vol']*100:>7.1f}% "
              f"{row['sharpe']:>8.2f} "
              f"{row['max_dd']*100:>9.1f}% "
              f"${row['end_eq']:>11,.0f}"
              f"{flag}")

    print("=" * 70)

    positive_years = (df["return"] > 0).sum()
    negative_years = (df["return"] < 0).sum()
    best_year      = df["return"].idxmax()
    worst_year     = df["return"].idxmin()

    print(f"\n  Positive years: {positive_years} / {len(df)}")
    print(f"  Negative years: {negative_years} / {len(df)}")
    print(f"  Best year:      {best_year} ({df.loc[best_year, 'return']*100:.1f}%)")
    print(f"  Worst year:     {worst_year} ({df.loc[worst_year, 'return']*100:.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    # Self-test with synthetic data
    np.random.seed(42)
    dates = pd.bdate_range("2021-01-01", periods=1000)
    fake_rets = np.random.normal(0.0004, 0.008, 1000)
    equity = pd.Series(INITIAL_CAPITAL * np.cumprod(1 + fake_rets), index=dates)

    fake_trades = pd.DataFrame({
        "ticker": ["ES=F"] * 50,
        "direction": np.random.choice([1, -1], 50),
        "entry_date": dates[:50],
        "exit_date": dates[3:53],
        "entry_price": 4000.0,
        "exit_price": 4010.0,
        "size": 1.0,
        "pnl": np.random.normal(50, 400, 50),
        "exit_reason": np.random.choice(
            ["take_profit", "stop_loss", "time_stop"], 50, p=[0.5, 0.3, 0.2]),
    })

    print_report(full_report(equity, fake_trades))
    print_annual_returns(equity)