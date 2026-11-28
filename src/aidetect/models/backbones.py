"""timm backbones that take [0, 1] images and return a pooled feature vector."""

from __future__ import annotations

import timm
import torch
from torch import nn


class Backbone(nn.Module):
    """Wraps a timm model with its classifier removed.

    The backbone normalizes its own input with the mean/std it was pretrained
    with, so ResNet (ImageNet stats) and ViT (0.5 / 0.5) can share one input in
    the hybrid model.

    ResNet-50 returns the 2048-d globally pooled feature; ViT-B/16 returns the
    768-d CLS token.
    """

    def __init__(self, name: str, pretrained: bool = True, grad_checkpointing: bool = False):
        super().__init__()
        self.name = name
        self.model = timm.create_model(name, pretrained=pretrained, num_classes=0)
        if grad_checkpointing:
            self.model.set_grad_checkpointing(True)
        cfg = self.model.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))

    @property
    def num_features(self) -> int:
        return self.model.num_features

    @property
    def is_vit(self) -> bool:
        return hasattr(self.model, "blocks") and hasattr(self.model, "patch_embed")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)
