"""Download the datasets from free public Hugging Face mirrors (no account needed).

* 140k Real and Fake Faces: ``TheKernel01/140k-Real-and-Fake-Faces``, parquet
  shards with the original 100k / 20k / 20k split, label 0 = real, 1 = fake.
* DFDC: ``191fa07121/deepfake-detection-challenge``, a mirror of Kaggle's
  ``train_sample_videos`` (400 labelled videos, 77 real / 323 fake). Only the
  videos picked by :func:`select_videos` are downloaded.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm

from .dfdc import select_videos

log = logging.getLogger("aidetect.data")

FACES140K_REPO = "TheKernel01/140k-Real-and-Fake-Faces"
DFDC_REPO = "191fa07121/deepfake-detection-challenge"


def download_faces140k(out: str | Path) -> Path:
    out = Path(out)
    snapshot_download(FACES140K_REPO, repo_type="dataset", local_dir=out, allow_patterns=["data/*.parquet"])
    log.info("140k faces parquet shards in %s", out / "data")
    return out


def download_dfdc_subset(out: str | Path, max_videos: int | None = None, balance: bool = True,
                         seed: int = 42) -> Path:
    """Download metadata.json plus the selected videos into ``<out>/train_sample_videos``."""
    video_dir = Path(out) / "train_sample_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    meta_path = hf_hub_download(DFDC_REPO, "metadata.json", repo_type="dataset", local_dir=video_dir)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    labels = {name: int(info["label"].upper() == "FAKE") for name, info in meta.items()}
    chosen = select_videos(labels, max_videos, balance, seed)

    # Keep metadata.json limited to what is on disk, so prepare_dfdc sees a consistent folder.
    Path(meta_path).write_text(json.dumps({name: meta[name] for name in chosen}, indent=1), encoding="utf-8")
    for name in tqdm(chosen, desc="dfdc videos"):
        hf_hub_download(DFDC_REPO, name, repo_type="dataset", local_dir=video_dir)
    log.info("Downloaded %d DFDC videos (%d fake) to %s", len(chosen), sum(labels[n] for n in chosen), video_dir)
    return video_dir
