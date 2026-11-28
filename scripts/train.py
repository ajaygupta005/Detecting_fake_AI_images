"""Train one model, or resume an interrupted run.

    python scripts/train.py --config configs/resnet50.yaml
    python scripts/train.py --config configs/hybrid.yaml --set data.max_train_samples=20000 train.epochs=3
    python scripts/train.py --resume outputs/runs/resnet50_<time>
"""

from __future__ import annotations

import argparse

from aidetect.config import load_config
from aidetect.pipeline import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--resume", metavar="RUN_DIR", help="continue from RUN_DIR/last.pt with its saved config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    if args.resume:
        run_dir = train(None, resume_dir=args.resume)
    else:
        run_dir = train(load_config(args.config, args.set))
    print(f"RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
