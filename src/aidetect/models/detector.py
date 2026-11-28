"""Detectors: a single backbone (CNN or ViT) or the CNN + ViT hybrid.

All three share the same MLP head and output ONE logit; sigmoid(logit) is the
probability that the image is fake.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from .backbones import Backbone


class MLPHead(nn.Module):
    def __init__(self, in_features: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class SingleBackboneDetector(nn.Module):
    """ResNet-50 (2048-d) or ViT-B/16 (768-d) followed by the MLP head."""

    def __init__(self, backbone: Backbone, head_hidden: int, dropout: float):
        super().__init__()
        self.backbone = backbone
        self.head = MLPHead(backbone.num_features, head_hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    @property
    def cnn(self) -> Backbone | None:
        return None if self.backbone.is_vit else self.backbone

    @property
    def vit(self) -> Backbone | None:
        return self.backbone if self.backbone.is_vit else None


class HybridDetector(nn.Module):
    """Slide 9: the same image goes through both backbones; the 2048-d CNN
    feature and the 768-d ViT CLS token are concatenated (2816-d) and classified
    by the MLP head. Both backbones are fine-tuned together."""

    def __init__(self, cnn: Backbone, vit: Backbone, head_hidden: int, dropout: float):
        super().__init__()
        self.cnn = cnn
        self.vit = vit
        self.head = MLPHead(cnn.num_features + vit.num_features, head_hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.cnn(x), self.vit(x)], dim=1))


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.arch == "resnet50":
        backbone = Backbone(cfg.cnn_backbone, cfg.pretrained, cfg.grad_checkpointing)
        return SingleBackboneDetector(backbone, cfg.head_hidden, cfg.dropout)
    if cfg.arch == "vit_b16":
        backbone = Backbone(cfg.vit_backbone, cfg.pretrained, cfg.grad_checkpointing)
        return SingleBackboneDetector(backbone, cfg.head_hidden, cfg.dropout)
    if cfg.arch == "hybrid":
        cnn = Backbone(cfg.cnn_backbone, cfg.pretrained, cfg.grad_checkpointing)
        vit = Backbone(cfg.vit_backbone, cfg.pretrained, cfg.grad_checkpointing)
        return HybridDetector(cnn, vit, cfg.head_hidden, cfg.dropout)
    raise ValueError(f"Unknown model.arch '{cfg.arch}' (expected resnet50 | vit_b16 | hybrid)")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
