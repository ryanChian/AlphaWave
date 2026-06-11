"""scanner.py — daily signal scanner for all 12 validated assets.

Run once after market close every day:
    python scanner.py

Fetches fresh data, runs entry logic, prints any assets with active
entry signals. No exchange connection needed — this is the paper
trading alert system.
"""
import os
from datetime import datetime, timezone

import pandas as pd

import config
from data.fetch import fetch_symbol
from data.clean import clean
from strategy.signals import add_signals


def scan() -> None:
    print(f"\n{'='*60}")
    print(f"CRYPTOWAVE SIGNAL SCANNER")
    print(f"Run time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'='*60}\n")

    signals_found = []
    no_signal = []

    for symbol in config.SYMBOLS:
        try:
            # Fresh data pull
            df = fetch_symbol(symbol)
            df = clean(df)

            # Run signals with this symbol's validated params
            p = config.params_for(symbol)
            df = add_signals(df, p)

            # Check last closed candle (yesterday's close)
            last = df.iloc[-1]
            prev = df.iloc[-2]

            entry = bool(df["entry_signal"].iloc[-1])
            rsi   = round(float(last["rsi"]), 1)
            close = round(float(last["close"]), 4)
            ema_fast = round(float(last["ema_fast"]), 4)
            ema_slow = round(float(last["ema_slow"]), 4)
            above_200 = bool(last["close"] > last["sma_200"])
            above_50  = bool(last["close"] > last["sma_50"])

            if entry:
                signals_found.append({
                    "symbol": symbol,
                    "close": close,
                    "rsi": rsi,
                    "ema_fast": ema_fast,
                    "ema_slow": ema_slow,
                    "above_200": above_200,
                    "above_50": above_50,
                })
            else:
                no_signal.append(symbol)

        except Exception as e:
            print(f"  ERROR {symbol}: {e}")

    # Print results
    if signals_found:
        print(f"🟢 ENTRY SIGNALS FOUND ({len(signals_found)}):\n")
        for s in signals_found:
            print(f"  {'='*50}")
            print(f"  {s['symbol']}")
            print(f"  Close     : {s['close']}")
            print(f"  RSI       : {s['rsi']}")
            print(f"  EMA 9     : {s['ema_fast']}")
            print(f"  EMA 21    : {s['ema_slow']}")
            print(f"  Above 50  : {s['above_50']}")
            print(f"  Above 200 : {s['above_200']}")
            print(f"  ACTION    : BUY at tomorrow's open")
            print(f"  {'='*50}\n")
    else:
        print("⬜ No entry signals today. Stay in cash.\n")

    print(f"Scanned {len(config.SYMBOLS)} assets — "
          f"{len(signals_found)} signal(s), {len(no_signal)} no signal\n")


if __name__ == "__main__":
    scan()