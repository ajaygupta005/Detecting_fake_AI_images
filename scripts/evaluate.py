"""Clean, robustness (JPEG / blur / resize / noise) and DFDC cross-dataset evaluation.

    python scripts/evaluate.py --checkpoint outputs/runs/resnet50_<time>/best.pt
Results go to <run>/eval/results.csv.
"""

from __future__ import annotations

import argparse

from aidetect.pipeline import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cross-manifest", default=None, help="defaults to data.cross_manifest in the run config")
    parser.add_argument("--max-samples", type=int, default=None, help="subsample the test split for speed")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    results = evaluate(args.checkpoint, args.cross_manifest, args.max_samples, args.num_workers)
    print(results[["dataset", "level", "corruption", "roc_auc", "f1", "precision", "recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
