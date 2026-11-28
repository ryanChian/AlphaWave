"""Daily live scanner for the v1 trend-basket entry rule.

Runs after the US close (v1 ran it on PythonAnywhere at 4:05pm ET) and appends new
entry signals to signals.json. Needs ALPHAVANTAGE_API_KEY (see .env.example).

Note: the trend_basket study rates this rule Inconclusive; this scanner is kept for
paper-trading the v1 system, not as a recommendation to trade it.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from alphawave.config import REPO_ROOT, load_study_config, read_yaml
from alphawave.data.alpha_vantage import av_fetch
from alphawave.data.clean import clean
from alphawave.features.trend_rules import add_signals, params_for

SIGNALS_LOG = REPO_ROOT / "signals.json"
STUDY_CONFIG = REPO_ROOT / "studies" / "trend_basket" / "config.yaml"
log = logging.getLogger("alphawave.scanner")


def load_signals(path: Path = SIGNALS_LOG) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def scan() -> int:
    config = load_study_config(STUDY_CONFIG)
    sig, symbols = config["study"]["signal"], load_study_universe(config)
    existing = load_signals()
    seen = {(s["symbol"], s["signal_date"]) for s in existing}
    new, errors = [], 0
    log.info("AlphaWave scanner, %s", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    for symbol in symbols:
        try:
            df = add_signals(clean(av_fetch(symbol)), params_for(symbol, sig["defaults"], sig["symbol_params"]))
        except Exception as exc:  # one bad symbol must not stop the scan
            log.error("%s: %s", symbol, exc)
            errors += 1
            continue
        last, date = df.iloc[-1], str(df.index[-1].date())
        if bool(last["entry_signal"]) and (symbol, date) not in seen:
            new.append({"symbol": symbol, "signal_date": date, "close": round(float(last["close"]), 4),
                        "rsi": round(float(last["rsi"]), 1), "status": "pending_entry"})
            log.info("SIGNAL %s close=%.4f rsi=%.1f -> buy at next open", symbol, last["close"], last["rsi"])
    SIGNALS_LOG.write_text(json.dumps([*existing, *new], indent=2))
    log.info("Scanned %d assets, %d new signal(s), %d error(s)", len(symbols), len(new), errors)
    return 1 if errors == len(symbols) else 0


def load_study_universe(config: dict) -> list[str]:
    return read_yaml(REPO_ROOT / config["study"]["data"]["universe_file"])["symbols"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(scan())
