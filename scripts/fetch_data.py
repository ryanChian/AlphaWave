"""Download daily prices for a universe into data/raw/prices/.

    pip install -e ".[data]"
    python scripts/fetch_data.py                       # v1 universe from Yahoo
    python scripts/fetch_data.py --symbols QQQ NVDA
"""

from __future__ import annotations

import argparse
import logging
import sys

from alphawave.config import REPO_ROOT, read_yaml
from alphawave.data.clean import clean
from alphawave.data.yahoo import DEFAULT_LOOKBACK_DAYS, fetch_symbol

log = logging.getLogger("alphawave.fetch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", default="configs/universe_v1.yaml")
    parser.add_argument("--symbols", nargs="*")
    parser.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    universe = read_yaml(REPO_ROOT / args.universe)
    symbols = args.symbols or universe["symbols"]
    out_dir = REPO_ROOT / universe.get("price_dir", "data/raw/prices")
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for symbol in symbols:
        try:
            df = clean(fetch_symbol(symbol, args.lookback_days))
        except Exception as exc:  # keep going; report every failure at the end
            log.error("%s: %s", symbol, exc)
            failed += 1
            continue
        df.to_csv(out_dir / f"{symbol}.csv")
        log.info("%-9s %5d rows  %s -> %s", symbol, len(df), df.index[0].date(), df.index[-1].date())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
