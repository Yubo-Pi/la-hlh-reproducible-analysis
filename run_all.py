#!/usr/bin/env python3
from __future__ import annotations

import argparse
import warnings
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "multicenter_cytokine_source_data.xls"


def main():
    # scikit-learn 1.8 emits this same forward-compatibility notice for every
    # fitted fold.  It is irrelevant to the pinned analysis and can otherwise
    # produce tens of thousands of duplicate log lines.
    warnings.filterwarnings(
        "ignore",
        message=r"'penalty' was deprecated.*",
        category=FutureWarning,
        module=r"sklearn\.linear_model\._logistic",
    )
    parser = argparse.ArgumentParser(description="Reproduce the LA-HLH manuscript analyses, tables and figures from the supplied workbook.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the 119-column source .xls workbook")
    parser.add_argument("--output", type=Path, default=HERE / "outputs", help="Output directory")
    parser.add_argument("--mode", choices=["full", "quick"], default="full", help="Full uses 10,000 bootstraps and 200 curve bootstraps; quick reduces only bootstrap counts")
    args = parser.parse_args()

    # Keep the scientific stack import lazy so `--help` remains instant and
    # does not initialize plotting/font caches.
    from lahhlh_repro.pipeline import run_pipeline

    run_pipeline(args.data, args.output, args.mode)


if __name__ == "__main__":
    main()
