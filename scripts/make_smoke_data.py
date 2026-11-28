"""Create a tiny synthetic dataset to smoke-test the full pipeline without downloads.

"Real" images are smooth noise, "fake" ones carry a faint periodic pattern (like
GAN upsampling artifacts). Writes raw files in the 140k-faces layout plus a
DFDC-style cross-dataset manifest with video groups.

    python scripts/make_smoke_data.py
    python scripts/prepare_faces140k.py --src data/smoke/raw --out data/smoke/faces140k
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aidetect.data.manifest import write_manifest


def _image(rng: np.random.Generator, fake: bool, size: int = 256) -> Image.Image:
    base = rng.normal(0.5, 0.15, (size // 16, size // 16, 3))
    img = np.array(Image.fromarray((base.clip(0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC))
    img = img.astype(np.float32) / 255
    if fake:
        yy, xx = np.mgrid[0:size, 0:size]
        img += 0.06 * (np.sin(np.pi * xx / 2) * np.sin(np.pi * yy / 2))[..., None]
    return Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/smoke")
    parser.add_argument("--per-class", type=int, default=64)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    out = Path(args.out)

    counts = {"train": args.per_class, "valid": args.per_class // 4, "test": args.per_class // 4}
    for split, n in counts.items():
        for cls in ("real", "fake"):
            folder = out / "raw" / "real_vs_fake" / "real-vs-fake" / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                _image(rng, cls == "fake").save(folder / f"{i:05d}.jpg", quality=95)

    rows = []
    for video in range(8):
        label = video % 2
        for frame in range(4):
            path = out / "dfdc" / f"v{video}_{frame}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            _image(rng, bool(label), 224).save(path, quality=95)
            rows.append({"path": path, "label": label, "split": "test", "source": "dfdc", "group": f"v{video}"})
    write_manifest(pd.DataFrame(rows), out / "dfdc" / "manifest.csv")
    print(f"Smoke data written to {out}")


if __name__ == "__main__":
    main()
