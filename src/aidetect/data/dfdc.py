"""Prepare a DFDC subset for cross-dataset testing.

Expects a folder of DFDC ``.mp4`` videos with a ``metadata.json`` that maps each
file to ``{"label": "REAL" | "FAKE", ...}`` (for example Kaggle's
``train_sample_videos``). Frames are sampled evenly per video, the face is
cropped, resized to 224 x 224 and saved as JPEG at the SAME quality as the
training data. The ``group`` column holds the video id for video-level scoring.
"""

from __future__ import annotations

import json
import logging
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .. import FAKE, REAL
from .faces import FaceCropper
from .manifest import write_manifest

log = logging.getLogger("aidetect.data")


def load_dfdc_metadata(video_dir: Path) -> dict[str, int]:
    """Return {video file name: label} from one or more metadata.json files."""
    labels: dict[str, int] = {}
    for meta_path in sorted(video_dir.rglob("metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for name, info in meta.items():
            labels[name] = FAKE if info["label"].upper() == "FAKE" else REAL
    if not labels:
        raise FileNotFoundError(f"No metadata.json with labels found under {video_dir}")
    return labels


def select_videos(labels: dict[str, int], max_videos: int | None, balance: bool, seed: int) -> list[str]:
    """Pick a subset of videos; ``balance`` keeps equal real and fake counts."""
    rng = random.Random(seed)
    real = sorted(v for v, y in labels.items() if y == REAL)
    fake = sorted(v for v, y in labels.items() if y == FAKE)
    rng.shuffle(real)
    rng.shuffle(fake)
    if balance:
        n = min(len(real), len(fake))
        if max_videos:
            n = min(n, max_videos // 2)
        return real[:n] + fake[:n]
    chosen = real + fake
    rng.shuffle(chosen)
    return chosen[:max_videos] if max_videos else chosen


def _process_video(task: tuple[str, str, int, int, int, float]) -> list[dict]:
    video_path, out_dir, label, frames_per_video, quality, margin = task
    video_path, out_dir = Path(video_path), Path(out_dir)
    cropper = FaceCropper(margin=margin)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows: list[dict] = []
    if total <= 0:
        log.warning("Cannot read %s", video_path)
        return rows
    for frame_idx in np.linspace(0, total - 1, frames_per_video).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok:
            continue
        face = cropper.crop(frame)
        if face is None:
            continue
        dst = out_dir / ("fake" if label == FAKE else "real") / f"{video_path.stem}_{frame_idx:04d}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(face).save(dst, "JPEG", quality=quality)
        rows.append({"path": dst, "label": label, "split": "test", "source": "dfdc", "group": video_path.stem})
    cap.release()
    return rows


def prepare_dfdc(
    video_dir: str | Path,
    out: str | Path,
    frames_per_video: int = 10,
    max_videos: int | None = None,
    balance: bool = True,
    jpeg_quality: int = 95,
    margin: float = 1.3,
    workers: int = 4,
    seed: int = 42,
) -> Path:
    video_dir, out = Path(video_dir), Path(out)
    labels = load_dfdc_metadata(video_dir)
    available = {p.name: p for p in video_dir.rglob("*.mp4")}
    labels = {name: y for name, y in labels.items() if name in available}
    chosen = select_videos(labels, max_videos, balance, seed)
    log.info("DFDC: %d videos available, %d selected (balance=%s), face detector: %s", len(labels),
             len(chosen), balance, FaceCropper().method)

    tasks = [(str(available[name]), str(out), labels[name], frames_per_video, jpeg_quality, margin) for name in chosen]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for video_rows in tqdm(pool.map(_process_video, tasks), total=len(tasks), desc="dfdc"):
            rows.extend(video_rows)
    if not rows:
        raise RuntimeError("No faces were extracted from DFDC videos")

    df = pd.DataFrame(rows)
    manifest = write_manifest(df, out / "manifest.csv")
    log.info("Wrote %s: %d frames from %d videos\n%s", manifest, len(df), df["group"].nunique(),
             df.groupby("label")["group"].nunique().rename("videos").to_string())
    return manifest
