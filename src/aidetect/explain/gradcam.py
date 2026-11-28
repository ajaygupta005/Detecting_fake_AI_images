"""Grad-CAM (Selvaraju et al., 2017) for ResNet-50 and the hybrid's CNN branch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Heatmap of the regions that push the logit towards ``target``.

    ``target='fake'`` explains the fake score, ``'real'`` the real score.
    """

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            layer.register_forward_hook(self._save_activation),
            layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def __call__(self, images: torch.Tensor, target: str = "fake") -> torch.Tensor:
        """Return heatmaps (B, H, W) in [0, 1] at the input resolution."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        images = images.clone().requires_grad_(True)
        logits = self.model(images)
        score = logits if target == "fake" else -logits
        score.sum().backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)            # (B, C, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # (B, 1, h, w)
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        flat = cam.flatten(1)
        lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
        return ((flat - lo) / (hi - lo + 1e-8)).view_as(cam)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def resnet_target_layer(cnn_backbone: nn.Module) -> nn.Module:
    """Last convolutional stage of a timm ResNet (7 x 7 at 224 input)."""
    return cnn_backbone.model.layer4
