"""Event-driven backtest engine. Honesty guarantees:

1. NEXT-BAR EXECUTION — signal on close of t, fill at open of t+1 (no lookahead).
2. PESSIMISTIC INTRABAR — if a candle hits both SL and TP, the STOP fires.
3. COSTS ON EVERY SIDE — fee + slippage applied on entry and exit.
4. GAP-THROUGH FILLS — gaps past your stop fill at the open, not the stop price.
"""
import pandas as pd

import config
from strategy.signals import add_signals


def _cost_mult_buy() -> float:
    return 1.0 + (config.FEE_BPS + config.SLIPPAGE_BPS) / 10_000.0


def _cost_mult_sell() -> float:
    return 1.0 - (config.FEE_BPS + config.SLIPPAGE_BPS) / 10_000.0


def _close_trade(d0, d1, px_in, px_out, reason):
    return {"entry_date": d0, "exit_date": d1, "entry_px": round(px_in, 2),
            "exit_px": round(px_out, 2), "ret_pct": round((px_out / px_in - 1) * 100, 2),
            "days_held": (d1 - d0).days, "exit_reason": reason}


def run_backtest(df: pd.DataFrame, symbol: str) -> dict:
    df = add_signals(df)
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    entry_sig = df["entry_signal"].values
    z_exit = df["zscore_exit"].values
    idx = df.index

    cash = config.INITIAL_CAPITAL
    units = 0.0
    in_pos = False
    entry_px = high_water = 0.0
    pending_entry = pending_exit = False

    trades, equity_curve = [], []

    for i in range(len(df)):
        # ---- Execute orders queued from yesterday's close, at today's open ----
        if pending_entry and not in_pos:
            fill = o[i] * _cost_mult_buy()
            spend = cash * config.POSITION_FRACTION
            units = spend / fill
            cash -= spend
            entry_px = fill
            high_water = fill
            in_pos = True
            entry_date = idx[i]
        pending_entry = False

        if pending_exit and in_pos:
            fill = o[i] * _cost_mult_sell()
            cash += units * fill
            trades.append(_close_trade(entry_date, idx[i], entry_px, fill, "zscore"))
            units, in_pos = 0.0, False
        pending_exit = False

        # ---- Intrabar exits (stop checked BEFORE target: pessimistic) ----
        if in_pos:
            stop_px = entry_px * (1 - config.STOP_LOSS)
            if config.USE_TRAILING_STOP:
                high_water = max(high_water, h[i])
                stop_px = max(stop_px, high_water * (1 - config.TRAILING_STOP))
            tp_px = entry_px * (1 + config.TAKE_PROFIT)

            if l[i] <= stop_px:
                raw = min(o[i], stop_px)            # gap-through realism
                fill = raw * _cost_mult_sell()
                cash += units * fill
                trades.append(_close_trade(entry_date, idx[i], entry_px, fill, "stop"))
                units, in_pos = 0.0, False
            elif not config.USE_TRAILING_STOP and h[i] >= tp_px:
                raw = max(o[i], tp_px)
                fill = raw * _cost_mult_sell()
                cash += units * fill
                trades.append(_close_trade(entry_date, idx[i], entry_px, fill, "take_profit"))
                units, in_pos = 0.0, False

        # ---- Evaluate today's close → queue orders for tomorrow's open ----
        if in_pos and z_exit[i]:
            # Crash protection mode: only honor zscore exit if the trade is
            # losing. Winners run to TP/stop instead of being beheaded early.
            if (not config.ZSCORE_EXIT_ONLY_WHEN_RED) or c[i] < entry_px:
                pending_exit = True
        if (not in_pos) and entry_sig[i]:
            pending_entry = True

        equity_curve.append(cash + units * c[i])

    eq = pd.Series(equity_curve, index=idx, name=symbol)
    return {"symbol": symbol, "equity": eq, "trades": pd.DataFrame(trades)}