"""Prepare the "140k Real and Fake Faces" dataset.

Two source layouts are supported:

* Hugging Face parquet (``TheKernel01/140k-Real-and-Fake-Faces``)::

      data/{train,validation,test}-*.parquet   columns: image{bytes}, label (0 real, 1 fake)

* Kaggle folders (``xhlulu/140k-real-and-fake-faces``)::

      real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/*.jpg

Real faces come from FFHQ, fakes from StyleGAN, all 256 x 256. Every image is
resized to 224 x 224 and re-saved as JPEG at ONE fixed quality, so real and fake
share the same format and compression and the model cannot use them as a shortcut.
"""

from __future__ import annotations

import io
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from .. import FAKE, REAL
from .manifest import write_manifest

log = logging.getLogger("aidetect.data")

SPLIT_NAMES = {"train": "train", "valid": "val", "validation": "val", "val": "val", "test": "test"}
CLASS_LABELS = {"real": REAL, "fake": FAKE}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _save_resized(source, dst: str, size: int, quality: int) -> bool:
    dst_path = Path(dst)
    if dst_path.exists():
        return True
    try:
        with Image.open(source) as img:
            img = img.convert("RGB").resize((size, size), Image.BICUBIC)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst_path, "JPEG", quality=quality)
        return True
    except OSError as err:  # corrupt / unreadable image
        log.warning("Skipping %s: %s", dst, err)
        return False


def _process_file(task: tuple[str, str, int, int]) -> bool:
    src, dst, size, quality = task
    return _save_resized(src, dst, size, quality)


def _process_bytes(task: tuple[bytes, str, int, int]) -> bool:
    data, dst, size, quality = task
    return _save_resized(io.BytesIO(data), dst, size, quality)


# --------------------------------------------------------------------------- Kaggle folders
def find_split_root(src: Path) -> Path:
    """Locate the folder that holds train/valid/test, each with real/ and fake/."""
    for candidate in [src, *sorted(p for p in src.rglob("*") if p.is_dir())]:
        train = candidate / "train"
        if (train / "real").is_dir() and (train / "fake").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find train/real and train/fake under {src}")


def _from_folders(src: Path, out: Path, img_size: int, quality: int, workers: int,
                  limit_per_class: int | None) -> list[dict]:
    split_root = find_split_root(src)
    log.info("Found image folders under %s", split_root)
    rows, tasks = [], []
    for split_dir in sorted(p for p in split_root.iterdir() if p.is_dir() and p.name in SPLIT_NAMES):
        split = SPLIT_NAMES[split_dir.name]
        for class_name, label in CLASS_LABELS.items():
            files = sorted(p for p in (split_dir / class_name).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            for f in files[:limit_per_class] if limit_per_class else files:
                dst = out / split / class_name / f"{f.stem}.jpg"
                tasks.append((str(f), str(dst), img_size, quality))
                rows.append({"path": dst, "label": label, "split": split, "source": "faces140k",
                             "group": f"{class_name}_{f.stem}"})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ok = list(tqdm(pool.map(_process_file, tasks, chunksize=256), total=len(tasks), desc="faces140k"))
    return [r for r, good in zip(rows, ok) if good]


# --------------------------------------------------------------------------- HF parquet
def _from_parquet(shards: list[Path], out: Path, img_size: int, quality: int, workers: int,
                  limit_per_class: int | None) -> list[dict]:
    import pyarrow.parquet as pq

    rows: list[dict] = []
    counts: dict[tuple[str, int], int] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for shard in shards:
            split = SPLIT_NAMES[shard.name.split("-")[0]]
            parquet = pq.ParquetFile(shard)
            progress = tqdm(total=parquet.metadata.num_rows, desc=shard.name)
            row_offset = 0
            for batch in parquet.iter_batches(batch_size=1024, columns=["image", "label"]):
                tasks, batch_rows = [], []
                for i, (image, label) in enumerate(zip(batch.column("image").to_pylist(),
                                                       batch.column("label").to_pylist())):
                    key = (split, label)
                    if limit_per_class and counts.get(key, 0) >= limit_per_class:
                        continue
                    counts[key] = counts.get(key, 0) + 1
                    name = f"{shard.stem}_{row_offset + i:06d}"
                    class_name = "fake" if label == FAKE else "real"
                    dst = out / split / class_name / f"{name}.jpg"
                    tasks.append((image["bytes"], str(dst), img_size, quality))
                    batch_rows.append({"path": dst, "label": int(label), "split": split,
                                       "source": "faces140k", "group": name})
                ok = list(pool.map(_process_bytes, tasks, chunksize=64))
                rows.extend(r for r, good in zip(batch_rows, ok) if good)
                row_offset += batch.num_rows
                progress.update(batch.num_rows)
            progress.close()
    return rows


# --------------------------------------------------------------------------- entry point
def prepare_faces140k(
    src: str | Path,
    out: str | Path,
    img_size: int = 224,
    jpeg_quality: int = 95,
    workers: int = 8,
    limit_per_class: int | None = None,
) -> Path:
    """Resize + re-encode all images and write ``<out>/manifest.csv``."""
    src, out = Path(src), Path(out)
    shards = sorted(src.rglob("*.parquet"))
    if shards:
        log.info("Found %d parquet shards under %s", len(shards), src)
        rows = _from_parquet(shards, out, img_size, jpeg_quality, workers, limit_per_class)
    else:
        rows = _from_folders(src, out, img_size, jpeg_quality, workers, limit_per_class)

    df = pd.DataFrame(rows)
    manifest = write_manifest(df, out / "manifest.csv")
    log.info("Wrote %s\n%s", manifest, df.groupby(["split", "label"]).size().to_string())
    return manifest
