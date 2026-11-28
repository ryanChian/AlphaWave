"""Regenerate the results table in STUDY_TRACKER.md from outputs/*/summary.json.

    python scripts/build_tracker.py

Only the block between the AUTO markers is rewritten, so hand-written notes survive.
"""

from __future__ import annotations

import json
import sys

from alphawave.config import REPO_ROOT, read_yaml

TRACKER = REPO_ROOT / "STUDY_TRACKER.md"
START, END = "<!-- AUTO:START -->", "<!-- AUTO:END -->"


def _row(name: str) -> str:
    summary_path = REPO_ROOT / "outputs" / name / "summary.json"
    cfg = read_yaml(REPO_ROOT / "studies" / name / "config.yaml")
    if not summary_path.exists():
        return f"| [{name}](studies/{name}/) | {cfg.get('title', '')} | not run | | | | |"
    data = json.loads(summary_path.read_text())
    s = data["summary"]

    def num(key: str, spec: str) -> str:
        value = s.get(key)
        return format(value, spec) if isinstance(value, (int, float)) else "n/a"

    return (f"| [{name}](studies/{name}/) | {cfg.get('title', '')} | **{data['final_verdict']}** | "
            f"{s['primary_horizon']}d | {num('mean_ic', '+.4f')} [{num('ci_low', '+.3f')}, {num('ci_high', '+.3f')}] | "
            f"{num('nw_t', '.2f')} | {s['variations_tested']} | {num('adj_p', '.3g')} |")


def main() -> int:
    studies = sorted(p.name for p in (REPO_ROOT / "studies").iterdir()
                     if p.is_dir() and p.name != "template" and (p / "config.yaml").exists())
    table = "\n".join([
        "| Study | Signal | Verdict | Horizon | Mean IC [95% CI] | NW t | Variations | Bonferroni p |",
        "|---|---|---|---|---|---|---|---|",
        *(_row(n) for n in studies),
    ])
    text = TRACKER.read_text()
    if START not in text or END not in text:
        print(f"{TRACKER} is missing the AUTO markers", file=sys.stderr)
        return 1
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    TRACKER.write_text(f"{head}{START}\n{table}\n{END}{tail}")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
