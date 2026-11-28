"""Grad-CAM (ResNet-50, hybrid) and attention rollout (ViT, hybrid) figures.

    python scripts/explain.py --checkpoint outputs/runs/hybrid_<time>/best.pt
    python scripts/explain.py --checkpoint ... --manifest data/processed/dfdc/manifest.csv
"""

from __future__ import annotations

import argparse

from aidetect.pipeline import explain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None, help="defaults to the training manifest's test split")
    parser.add_argument("--split", default="test")
    parser.add_argument("-n", type=int, default=8, help="number of images (half real, half fake)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"Saved {explain(args.checkpoint, args.manifest, args.split, args.n, args.seed)}")


if __name__ == "__main__":
    main()
