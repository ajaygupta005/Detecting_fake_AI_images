"""Attention rollout (Abnar & Zuidema, 2020) for ViT-B/16.

timm computes attention with a fused kernel that never materializes the
weights, so we capture each block's input and recompute softmax(QK^T / sqrt(d))
from the block's own qkv projection.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class AttentionRollout:
    def __init__(self, vit_backbone: nn.Module, discard_ratio: float = 0.0):
        self.vit = vit_backbone.model
        self.discard_ratio = discard_ratio
        self._inputs: list[torch.Tensor] = []
        self._handles = [blk.attn.register_forward_pre_hook(self._save_input) for blk in self.vit.blocks]

    def _save_input(self, module, inputs):
        self._inputs.append(inputs[0].detach())

    @staticmethod
    def _attention_weights(attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        q, k = attn.q_norm(q), attn.k_norm(k)
        return ((q * attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)  # (B, heads, N, N)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, model: nn.Module) -> torch.Tensor:
        """Run ``model`` on ``images`` and return rollout maps (B, H, W) in [0, 1]."""
        self._inputs.clear()
        model.eval()
        model(images)

        result = None
        for blk, x in zip(self.vit.blocks, self._inputs):
            attn = self._attention_weights(blk.attn, x.float()).mean(dim=1)  # average heads
            if self.discard_ratio > 0:
                flat = attn.flatten(1)
                k = int(flat.shape[1] * self.discard_ratio)
                idx = flat.topk(k, dim=1, largest=False).indices
                flat.scatter_(1, idx, 0)
                attn = flat.view_as(attn)
            eye = torch.eye(attn.shape[-1], device=attn.device)
            attn = (attn + eye) / 2                       # account for the residual connection
            attn = attn / attn.sum(dim=-1, keepdim=True)
            result = attn if result is None else attn @ result

        prefix = getattr(self.vit, "num_prefix_tokens", 1)
        cls_to_patches = result[:, 0, prefix:]              # how much CLS draws from each patch
        side = int(cls_to_patches.shape[-1] ** 0.5)
        maps = cls_to_patches.reshape(-1, 1, side, side)
        maps = F.interpolate(maps, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        flat = maps.flatten(1)
        lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
        return ((flat - lo) / (hi - lo + 1e-8)).view_as(maps)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
