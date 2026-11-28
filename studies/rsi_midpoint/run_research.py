"""Run this study: python scripts/run_study.py <study> (or run this file directly)."""

from pathlib import Path

from alphawave.pipeline import run_study
from alphawave.reporting.report import ResearchReport

STUDY_DIR = Path(__file__).resolve().parent


def main() -> ResearchReport:
    return run_study(STUDY_DIR)


if __name__ == "__main__":
    report = main()
    print(f"{report.study}: {report.final_label} -> {report.outdir / 'report.md'}")
