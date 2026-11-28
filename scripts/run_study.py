"""Run one study and print its verdict.

    python scripts/run_study.py demo_planted_effect
    python scripts/run_study.py --all
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys

from alphawave.pipeline import STUDIES_DIR, resolve_study

log = logging.getLogger("alphawave")


def _studies() -> list[str]:
    return sorted(p.name for p in STUDIES_DIR.iterdir()
                  if p.is_dir() and p.name != "template" and (p / "config.yaml").exists())


def run_named_study(name: str):
    """Execute studies/<name>/run_research.py:main() so study-specific extras run too."""
    path = resolve_study(name) / "run_research.py"
    spec = importlib.util.spec_from_file_location(f"run_research_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", help="study folder name under studies/")
    parser.add_argument("--all", action="store_true", help="run every study")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    names = _studies() if args.all else [args.study]
    if not names or names == [None]:
        parser.error(f"name a study or pass --all. Available: {', '.join(_studies())}")
    failed = 0
    for name in names:
        try:
            report = run_named_study(name)
        except Exception as exc:  # report and continue so --all covers every study
            log.error("%s: FAILED (%s: %s)", name, type(exc).__name__, exc)
            failed += 1
            continue
        s = report.summary
        log.info("%-24s %-28s IC(%sd)=%+.4f  t=%.2f  adj_p=%.3g  -> %s/report.md",
                 name, report.final_label, s["primary_horizon"], s["mean_ic"], s["nw_t"], s["adj_p"], report.outdir)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
