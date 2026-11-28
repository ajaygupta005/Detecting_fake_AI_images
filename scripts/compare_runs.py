"""Combine the evaluation results of several runs into one table and plot.

    python scripts/compare_runs.py outputs/runs/resnet50_<t> outputs/runs/vit_b16_<t> outputs/runs/hybrid_<t>
"""

from __future__ import annotations

import argparse

from aidetect.pipeline import compare_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="outputs/comparison")
    args = parser.parse_args()
    print(compare_runs(args.runs, args.out).round(4).to_string())


if __name__ == "__main__":
    main()
