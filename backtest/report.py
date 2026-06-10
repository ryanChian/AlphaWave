"""Performance reporting. Auto-detects bar frequency so Sharpe annualization
is correct for daily (√365) AND intraday bars (√(365×bars_per_day))."""
import numpy as np
import pandas as pd


def _periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 365.0
    median_sec = pd.Series(index).diff().dt.total_seconds().median()
    return 365.25 * 24 * 3600 / max(median_sec, 1.0)


def report(result: dict) -> None:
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