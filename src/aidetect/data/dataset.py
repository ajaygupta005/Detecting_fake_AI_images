"""Dataset and DataLoader construction."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..utils.seed import seed_worker

Corruption = Callable[[torch.Tensor, int], torch.Tensor]


class ImageDataset(Dataset):
    """Reads images listed in a manifest DataFrame.

    Returns ``(image, label, index)``. An optional ``corruption`` is applied to
    the [0, 1] tensor after the transform; it receives the sample index so that
    random corruptions (noise) are reproducible.
    """

    def __init__(self, df: pd.DataFrame, transform: Callable, corruption: Corruption | None = None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform
        self.corruption = corruption

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as img:
            image = self.transform(img.convert("RGB"))
        if self.corruption is not None:
            image = self.corruption(image, index)
        return image, torch.tensor(self.labels[index], dtype=torch.float32), index


def build_loader(dataset: Dataset, batch_size: int, train: bool, num_workers: int, seed: int = 0) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )
