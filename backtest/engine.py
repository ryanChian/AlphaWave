# backtest/engine.py
"""
Backtest engine. Interfaces locked; signal/sizing lines stubbed until
partner modules (signals/, portfolio/) exist.

EXECUTION CONVENTIONS (do not violate — these prevent look-ahead bias):
  1. Signal computed on close of day t  ->  entry filled at close of day t+1.
  2. Stops checked against the day's HIGH/LOW from raw OHLC, not close.
  3. If stop and take-profit are both touched in the same bar, the STOP
     is assumed to fill first (conservative tie-break).
  4. No exit checks on the fill day itself — the day's high/low includes
     prices from before we entered.
"""
import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (ALL_TICKERS, DATA_DIR, ZSCORE_ENTRY, ZSCORE_EXIT,
                    STOP_LOSS_K, MAX_HOLD_DAYS, ANNUALIZATION,
                    INITIAL_CAPITAL)

# --- Partner modules: uncomment as they land ---
# from signals.zscore import compute_zscores        # (close_df) -> DataFrame, same shape
# from signals.volatility import realized_vol       # (close_df) -> DataFrame, annualized
# from portfolio.sizing import position_size        # (direction, vol) -> signed float
# from portfolio.risk_controls import apply_limits  # (positions_row, vols_row) -> capped row
# from backtest.costs import trade_cost             # (notional, n_contracts) -> dollars


def load_data():
    """Clean closes for signals; raw OHLC per ticker for stop fills."""
    close_path = os.path.join(DATA_DIR, "processed", "close_prices_clean.csv")
    close = pd.read_csv(close_path, index_col=0, parse_dates=True)

    ohlc = {}
    for t in close.columns:
        raw_path = os.path.join(DATA_DIR, "raw", f"{t.replace('=', '_')}.csv")
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        df = df[~df.index.duplicated(keep="first")]
        ohlc[t] = df[["Open", "High", "Low", "Close"]].reindex(close.index).ffill()

    print(f"Loaded closes: {close.shape[0]} rows x {close.shape[1]} tickers")
    print(f"Loaded OHLC for {len(ohlc)} tickers")
    return close, ohlc


def check_stop(position, bar):
    """Stop loss vs intraday extreme. Returns exit price or None."""
    stop = position["stop_price"]
    if position["direction"] == 1 and bar["Low"] <= stop:
        return stop
    if position["direction"] == -1 and bar["High"] >= stop:
        return stop
    return None


def run_backtest():
    close, ohlc = load_data()

    # ---- STUBS: swap for partner imports at integration ----
    # z = compute_zscores(close)
    # vol = realized_vol(close)
    z = pd.DataFrame(np.nan, index=close.index, columns=close.columns)    # STUB
    vol = pd.DataFrame(np.nan, index=close.index, columns=close.columns)  # STUB
    # ---------------------------------------------------------

    cash = INITIAL_CAPITAL
    open_positions = {}    # ticker -> position dict
    pending_entries = {}   # ticker -> +1/-1, fills at next close
    trades = []
    equity = []
    positions_log = []

    for today in close.index:

        # --- 1. Fill yesterday's pending signals at today's close ---
        for ticker in list(pending_entries):
            direction = pending_entries.pop(ticker)
            px = close.at[today, ticker]
            v = vol.at[today, ticker]
            if pd.isna(px) or pd.isna(v) or v <= 0:
                continue  # can't size or price the trade, drop the signal
            daily_vol = v / np.sqrt(ANNUALIZATION)
            stop = px * (1 - direction * STOP_LOSS_K * daily_vol)
            # size = position_size(direction, v)              # partner
            size = float(direction)                            # STUB: 1x
            open_positions[ticker] = dict(
                direction=direction, entry_price=px, entry_date=today,
                stop_price=stop, size=size, days_held=0)

        # --- 2. Exit checks (skip positions filled today) ---
        for ticker, pos in list(open_positions.items()):
            if pos["entry_date"] == today:
                continue
            pos["days_held"] += 1
            bar = ohlc[ticker].loc[today]

            exit_px, reason = None, None

            stop_px = check_stop(pos, bar)                 # 1) stop first
            if stop_px is not None:
                exit_px, reason = stop_px, "stop_loss"

            if exit_px is None:                            # 2) take profit
                zt = z.at[today, ticker]
                if pd.notna(zt) and abs(zt) <= ZSCORE_EXIT:
                    exit_px, reason = bar["Close"], "take_profit"

            if exit_px is None and pos["days_held"] >= MAX_HOLD_DAYS:
                exit_px, reason = bar["Close"], "time_stop" # 3) time stop

            if exit_px is not None:
                pnl = (pos["direction"] * (exit_px / pos["entry_price"] - 1)
                       * abs(pos["size"]) * INITIAL_CAPITAL)
                # pnl -= trade_cost(...)                    # partner: entry+exit costs
                cash += pnl
                trades.append(dict(
                    ticker=ticker, direction=pos["direction"],
                    entry_date=pos["entry_date"], exit_date=today,
                    entry_price=pos["entry_price"], exit_price=exit_px,
                    size=pos["size"], pnl=pnl, exit_reason=reason))
                del open_positions[ticker]

        # --- 3. New signals from today's close (fill tomorrow) ---
        for ticker in close.columns:
            if ticker in open_positions or ticker in pending_entries:
                continue
            zt = z.at[today, ticker]
            if pd.isna(zt):
                continue
            if zt <= -ZSCORE_ENTRY:
                pending_entries[ticker] = 1
            elif zt >= ZSCORE_ENTRY:
                pending_entries[ticker] = -1

        # --- 4. Mark equity: cash + unrealized on open positions ---
        unrealized = 0.0
        pos_row = {t: 0.0 for t in close.columns}
        for ticker, pos in open_positions.items():
            px = close.at[today, ticker]
            if pd.notna(px):
                unrealized += (pos["direction"] * (px / pos["entry_price"] - 1)
                               * abs(pos["size"]) * INITIAL_CAPITAL)
            pos_row[ticker] = pos["size"]
        equity.append(cash + unrealized)
        positions_log.append(pos_row)

    equity = pd.Series(equity, index=close.index, name="equity")
    trades = pd.DataFrame(trades)
    positions = pd.DataFrame(positions_log, index=close.index)

    print(f"\nBacktest complete: {len(trades)} trades, "
          f"final equity ${equity.iloc[-1]:,.0f}")
    return equity, trades, positions


if __name__ == "__main__":
    equity, trades, positions = run_backtest()
    from backtest.metrics import full_report, print_report
    print_report(full_report(equity, trades, positions))
