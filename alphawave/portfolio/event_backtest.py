"""Event-driven backtest engine (per-symbol params).

Honesty guarantees:
1. NEXT-BAR EXECUTION — signal on close of t, fill at open of t+1.
2. PESSIMISTIC INTRABAR — candle hits both SL and TP → the STOP fires.
3. COSTS ON EVERY SIDE — fee + slippage on entry and exit.
4. GAP-THROUGH FILLS — gaps past your stop fill at the open.

Ported from AlphaWave 1.0 (backtest/engine.py). Used by the trend_basket study to audit
the v1 headline numbers; new studies use alphawave.portfolio.backtest instead."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from alphawave.features.trend_rules import add_signals

INITIAL_CAPITAL = 10_000.0
POSITION_FRACTION = 0.95


def _cost_buy(p) -> float:
    return 1.0 + (p.FEE_BPS + p.SLIPPAGE_BPS) / 10_000.0


def _cost_sell(p) -> float:
    return 1.0 - (p.FEE_BPS + p.SLIPPAGE_BPS) / 10_000.0


def _close_trade(d0, d1, px_in, px_out, reason):
    return {"entry_date": d0, "exit_date": d1, "entry_px": round(px_in, 2),
            "exit_px": round(px_out, 2), "ret_pct": round((px_out / px_in - 1) * 100, 2),
            "days_held": (d1 - d0).days, "exit_reason": reason}


def run_event_backtest(df: pd.DataFrame, symbol: str, p: SimpleNamespace,
                       initial_capital: float = INITIAL_CAPITAL,
                       position_fraction: float = POSITION_FRACTION) -> dict:
    df = add_signals(df, p)
    o, h, lo, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    entry_sig = df["entry_signal"].values
    z_exit = df["zscore_exit"].values
    idx = df.index

    cash = initial_capital
    units = 0.0
    in_pos = False
    entry_px = high_water = 0.0
    pending_entry = pending_exit = False

    trades, equity_curve = [], []

    for i in range(len(df)):
        if pending_entry and not in_pos:
            fill = o[i] * _cost_buy(p)
            spend = cash * position_fraction
            units = spend / fill
            cash -= spend
            entry_px = fill
            high_water = fill
            in_pos = True
            entry_date = idx[i]
        pending_entry = False

        if pending_exit and in_pos:
            fill = o[i] * _cost_sell(p)
            cash += units * fill
            trades.append(_close_trade(entry_date, idx[i], entry_px, fill, "zscore"))
            units, in_pos = 0.0, False
        pending_exit = False

        if in_pos:
            stop_px = entry_px * (1 - p.STOP_LOSS)
            if p.USE_TRAILING_STOP:
                high_water = max(high_water, h[i])
                stop_px = max(stop_px, high_water * (1 - p.TRAILING_STOP))
            tp_px = entry_px * (1 + p.TAKE_PROFIT)

            if lo[i] <= stop_px:
                raw = min(o[i], stop_px)
                fill = raw * _cost_sell(p)
                cash += units * fill
                trades.append(_close_trade(entry_date, idx[i], entry_px, fill, "stop"))
                units, in_pos = 0.0, False
            elif not p.USE_TRAILING_STOP and h[i] >= tp_px:
                raw = max(o[i], tp_px)
                fill = raw * _cost_sell(p)
                cash += units * fill
                trades.append(_close_trade(entry_date, idx[i], entry_px, fill, "take_profit"))
                units, in_pos = 0.0, False

        if in_pos and z_exit[i]:
            if (not p.ZSCORE_EXIT_ONLY_WHEN_RED) or c[i] < entry_px:
                pending_exit = True
        if (not in_pos) and entry_sig[i]:
            pending_entry = True

        equity_curve.append(cash + units * c[i])

    eq = pd.Series(equity_curve, index=idx, name=symbol)
    return {"symbol": symbol, "equity": eq, "trades": pd.DataFrame(trades)}
