"""Extract face crops from a DFDC subset for cross-dataset testing.

    python scripts/prepare_dfdc.py --videos data/raw/dfdc/train_sample_videos --out data/processed/dfdc
"""

from __future__ import annotations

import argparse

from aidetect.data.dfdc import prepare_dfdc
from aidetect.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", default="data/raw/dfdc/train_sample_videos")
    parser.add_argument("--out", default="data/processed/dfdc")
    parser.add_argument("--frames-per-video", type=int, default=10)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--no-balance", action="store_true", help="keep DFDC's natural real/fake imbalance")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="must match the training data")
    parser.add_argument("--margin", type=float, default=1.3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    get_logger("aidetect")
    prepare_dfdc(args.videos, args.out, args.frames_per_video, args.max_videos, not args.no_balance,
                 args.jpeg_quality, args.margin, args.workers, args.seed)


if __name__ == "__main__":
    main()
