"""Resize to 224 x 224, re-save as JPEG at one quality, write the manifest.

    python scripts/prepare_faces140k.py --src data/raw/faces140k --out data/processed/faces140k
"""

from __future__ import annotations

import argparse

from aidetect.data.faces140k import prepare_faces140k
from aidetect.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/raw/faces140k")
    parser.add_argument("--out", default="data/processed/faces140k")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-per-class", type=int, default=None, help="for quick tests only")
    args = parser.parse_args()
    get_logger("aidetect")
    prepare_faces140k(args.src, args.out, args.img_size, args.jpeg_quality, args.workers, args.limit_per_class)


if __name__ == "__main__":
    main()
