"""Download the datasets.

Default source: free public Hugging Face mirrors, no account or token needed.

    python scripts/download_data.py --what faces140k   # 140k Real and Fake Faces, ~4.0 GB parquet
    python scripts/download_data.py --what dfdc        # DFDC sample, 77 real + 77 fake videos, ~1.7 GB

``--source kaggle`` uses the original Kaggle copies instead; that needs a token at
%USERPROFILE%\\.kaggle\\kaggle.json and, for DFDC, accepting the competition rules.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from aidetect.utils import get_logger

KAGGLE_FACES = "xhlulu/140k-real-and-fake-faces"
KAGGLE_DFDC = "deepfake-detection-challenge"


def _kaggle(*args: str) -> None:
    token = Path.home() / ".kaggle" / "kaggle.json"
    if not token.exists():
        sys.exit(f"Kaggle token not found at {token}. Use --source hf, or create one at kaggle.com > Settings > API.")
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    subprocess.run([exe, *args], check=True)


def kaggle_faces(raw: Path) -> None:
    _kaggle("datasets", "download", "-d", KAGGLE_FACES, "-p", str(raw / "faces140k"), "--unzip")


def kaggle_dfdc(raw: Path) -> None:
    out = raw / "dfdc"
    _kaggle("competitions", "download", "-c", KAGGLE_DFDC, "-p", str(out))
    archive = out / f"{KAGGLE_DFDC}.zip"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out, members=[m for m in zf.namelist() if m.startswith("train_sample_videos/")])
    archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", choices=["faces140k", "dfdc", "all"], default="all")
    parser.add_argument("--source", choices=["hf", "kaggle"], default="hf")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--dfdc-max-videos", type=int, default=None, help="hf only; default: all balanced")
    parser.add_argument("--dfdc-no-balance", action="store_true", help="hf only; download all 400 videos")
    args = parser.parse_args()
    get_logger("aidetect")
    raw = Path(args.raw_dir)

    if args.source == "hf":
        from aidetect.data.download import download_dfdc_subset, download_faces140k

        if args.what in ("faces140k", "all"):
            download_faces140k(raw / "faces140k")
        if args.what in ("dfdc", "all"):
            download_dfdc_subset(raw / "dfdc", args.dfdc_max_videos, not args.dfdc_no_balance)
            from aidetect.data.faces import download_yunet

            print(f"Face detector: {download_yunet()}")
    else:
        if args.what in ("faces140k", "all"):
            kaggle_faces(raw)
        if args.what in ("dfdc", "all"):
            kaggle_dfdc(raw)


if __name__ == "__main__":
    main()
