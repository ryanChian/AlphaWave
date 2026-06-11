"""scanner.py — daily signal scanner for all 12 validated assets.

Runs automatically on PythonAnywhere at 4:05pm ET daily.
Uses Alpha Vantage for data (Yahoo Finance blocked on cloud IPs).
"""
import json
import os
from datetime import datetime, timezone

import config
from data.av_fetch import av_fetch
from data.clean import clean
from strategy.signals import add_signals

SIGNALS_LOG = "signals.json"


def load_signals() -> list:
    if os.path.exists(SIGNALS_LOG):
        with open(SIGNALS_LOG) as f:
            return json.load(f)
    return []


def save_signals(signals: list) -> None:
    with open(SIGNALS_LOG, "w") as f:
        json.dump(signals, f, indent=2)


def scan() -> None:
    print(f"\n{'='*60}")
    print(f"CRYPTOWAVE SIGNAL SCANNER")
    print(f"Run time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'='*60}\n")

    signals_found = []
    no_signal = []
    existing = load_signals()

    for symbol in config.SYMBOLS:
        try:
            df = av_fetch(symbol)
            df = clean(df)
            p = config.params_for(symbol)
            df = add_signals(df, p)

            last = df.iloc[-1]
            entry = bool(df["entry_signal"].iloc[-1])
            rsi    = round(float(last["rsi"]), 1)
            close  = round(float(last["close"]), 4)
            date   = str(df.index[-1].date())

            # Skip if already logged today
            already_logged = any(
                s["symbol"] == symbol and s["signal_date"] == date
                for s in existing
            )

            if entry and not already_logged:
                signal = {
                    "symbol":      symbol,
                    "signal_date": date,
                    "close":       close,
                    "rsi":         rsi,
                    "status":      "pending_entry",
                    "entry_px":    None,
                    "exit_px":     None,
                    "exit_date":   None,
                    "exit_reason": None,
                }
                signals_found.append(signal)
                existing.append(signal)
                print(f"  🟢 SIGNAL: {symbol}")
                print(f"     Close      : {close}")
                print(f"     RSI        : {rsi}")
                print(f"     Date       : {date}")
                print(f"     ACTION     : BUY at tomorrow's open\n")
            else:
                no_signal.append(symbol)

        except Exception as e:
            print(f"  ERROR {symbol}: {e}")

    save_signals(existing)

    if not signals_found:
        print("⬜ No entry signals today. Stay in cash.\n")

    print(f"Scanned {len(config.SYMBOLS)} assets — "
          f"{len(signals_found)} new signal(s)\n")


if __name__ == "__main__":
    scan()