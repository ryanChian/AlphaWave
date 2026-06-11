"""Performance reporting with combined portfolio summary.
Auto-detects bar frequency so Sharpe annualization is correct for
daily (√365) AND intraday bars (√(365×bars_per_day))."""
import numpy as np
import pandas as pd

_results_store: list[dict] = []


def _periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 365.0
    median_sec = pd.Series(index).diff().dt.total_seconds().median()
    return 365.25 * 24 * 3600 / max(median_sec, 1.0)


def report(result: dict) -> None:
    _results_store.append(result)
    eq, tr, sym = result["equity"], result["trades"], result["symbol"]
    ppy = _periods_per_year(eq.index)
    bar_label = "daily" if ppy < 400 else f"{ppy/365.25:.0f}/day"

    ret = eq.iloc[-1] / eq.iloc[0] - 1
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    cagr = (1 + ret) ** (1 / years) - 1
    per_bar = eq.pct_change().dropna()
    sharpe = per_bar.mean() / per_bar.std() * np.sqrt(ppy) if per_bar.std() > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()

    print(f"\n{'='*60}\n{sym}  |  {eq.index[0].date()} → {eq.index[-1].date()}  "
          f"[{bar_label} bars]\n{'='*60}")
    print(f"Final equity      : ${eq.iloc[-1]:>12,.2f}")
    print(f"Total return      : {ret*100:>11.2f}%")
    print(f"CAGR              : {cagr*100:>11.2f}%")
    print(f"Sharpe (annualzd) : {sharpe:>11.2f}")
    print(f"Max drawdown      : {dd*100:>11.2f}%")
    print(f"Trades            : {len(tr):>11d}")
    if len(tr):
        wins = tr[tr.ret_pct > 0]
        losses = tr[tr.ret_pct <= 0]
        print(f"Win rate          : {len(wins)/len(tr)*100:>10.1f}%")
        avg_w = wins.ret_pct.mean() if len(wins) else float("nan")
        avg_l = losses.ret_pct.mean() if len(losses) else float("nan")
        print(f"Avg win / loss    : {avg_w:>6.2f}% / {avg_l:.2f}%")
        print(f"Trades/month      : {len(tr)/max(years*12,1e-9):>11.2f}")
        print(f"Exit reasons      : {tr.exit_reason.value_counts().to_dict()}")
        print(tr.tail(10).to_string(index=False))
    else:
        print("ZERO trades fired. Entry filter is too strict for this window.")


def portfolio_summary() -> None:
    if not _results_store:
        return

    # Align all equity curves to common date range and combine
    equities = [r["equity"].rename(r["symbol"]) for r in _results_store]
    combined = pd.concat(equities, axis=1).ffill().dropna()

    # Equal weight — each asset gets 1/N of capital
    n = len(combined.columns)
    port = combined.mean(axis=1)
    port = port / port.iloc[0] * 10_000  # normalize to $10k start

    ppy = _periods_per_year(port.index)
    ret = port.iloc[-1] / port.iloc[0] - 1
    years = max((port.index[-1] - port.index[0]).days / 365.25, 1e-9)
    cagr = (1 + ret) ** (1 / years) - 1
    per_bar = port.pct_change().dropna()
    sharpe = per_bar.mean() / per_bar.std() * np.sqrt(ppy) if per_bar.std() > 0 else 0.0
    dd = (port / port.cummax() - 1).min()

    all_trades = pd.concat([r["trades"] for r in _results_store
                             if len(r["trades"])], ignore_index=True)
    total_trades = len(all_trades)
    trades_per_month = total_trades / max(years * 12, 1e-9)
    wins = all_trades[all_trades.ret_pct > 0]
    losses = all_trades[all_trades.ret_pct <= 0]

    print(f"\n{'='*60}")
    print(f"PORTFOLIO SUMMARY  ({n} assets, equal weight)")
    print(f"{'='*60}")
    print(f"Period            : {port.index[0].date()} → {port.index[-1].date()}")
    print(f"Assets            : {', '.join(combined.columns)}")
    print(f"Total return      : {ret*100:>11.2f}%")
    print(f"CAGR              : {cagr*100:>11.2f}%")
    print(f"Sharpe (annualzd) : {sharpe:>11.2f}")
    print(f"Max drawdown      : {dd*100:>11.2f}%")
    print(f"Total trades      : {total_trades:>11d}")
    print(f"Trades/month      : {trades_per_month:>11.2f}")
    if total_trades:
        print(f"Win rate          : {len(wins)/total_trades*100:>10.1f}%")
        print(f"Avg win / loss    : {wins.ret_pct.mean():.2f}% / {losses.ret_pct.mean():.2f}%")
    print(f"{'='*60}")