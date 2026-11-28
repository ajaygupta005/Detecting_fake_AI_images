"""Manifest CSVs: one row per image.

Columns: ``path`` (relative to the manifest's folder), ``label`` (0 real, 1 fake),
``split`` (train | val | test), ``source`` (dataset name) and ``group``
(an id for aggregation, e.g. the DFDC video a frame came from).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("path", "label", "split", "source", "group")


def write_manifest(df: pd.DataFrame, manifest_path: str | Path) -> Path:
    manifest_path = Path(manifest_path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    root = manifest_path.parent.resolve()
    out = df.copy()
    out["path"] = [Path(p).resolve().relative_to(root).as_posix() for p in out["path"]]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out[list(REQUIRED_COLUMNS)].to_csv(manifest_path, index=False)
    return manifest_path


def sample_per_label(df: pd.DataFrame, n_per_label: int | None = None, frac: float | None = None,
                     seed: int = 0) -> pd.DataFrame:
    """Stratified sample: ``n_per_label`` rows (or ``frac``) from each label."""
    parts = []
    for _, group in df.groupby("label"):
        n = min(len(group), n_per_label) if n_per_label is not None else round(len(group) * frac)
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


def read_manifest(manifest_path: str | Path, split: str | None = None) -> pd.DataFrame:
    """Read a manifest and return absolute image paths, optionally for one split."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run the matching prepare script first.")
    df = pd.read_csv(manifest_path, dtype={"group": str})
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{manifest_path} is missing columns: {sorted(missing)}")
    if split is not None:
        df = df[df["split"] == split]
        if df.empty:
            raise ValueError(f"No rows with split='{split}' in {manifest_path}")
    root = manifest_path.parent.resolve()
    df = df.reset_index(drop=True)
    df["path"] = [str(root / p) for p in df["path"]]
    df["label"] = df["label"].astype(int)
    return df
