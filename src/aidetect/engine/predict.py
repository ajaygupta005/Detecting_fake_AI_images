"""Batched inference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = True,
            desc: str = "predict") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fake probabilities, labels, dataset indices) in dataset order."""
    model.eval()
    probs, labels, indices = [], [], []
    use_amp = amp and device.type == "cuda"
    for images, targets, idx in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(targets)
        indices.append(idx)
    order = torch.cat(indices).argsort()
    return (torch.cat(probs)[order].numpy(), torch.cat(labels)[order].numpy(), torch.cat(indices)[order].numpy())
