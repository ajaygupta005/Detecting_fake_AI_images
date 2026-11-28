"""Test-time distortions for the robustness study (slide 11).

All functions take and return a float tensor (3, H, W) in [0, 1]:

* JPEG compression at quality 90 / 70 / 50
* Gaussian blur with sigma 1 / 2 / 3
* Resize round trip: down to 0.5x / 0.75x, back up to the input size
* Additive Gaussian noise with sigma 0.01 / 0.05 (seeded per sample)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from ..config import EvalConfig


def jpeg_compress(img: torch.Tensor, quality: int) -> torch.Tensor:
    as_uint8 = (img.clamp(0, 1) * 255).round().to(torch.uint8)
    return decode_jpeg(encode_jpeg(as_uint8, quality=int(quality))).float() / 255.0


def gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = 2 * math.ceil(3 * sigma) + 1
    return TF.gaussian_blur(img, kernel_size=[kernel, kernel], sigma=[sigma, sigma])


def resize_round_trip(img: torch.Tensor, scale: float) -> torch.Tensor:
    h, w = img.shape[-2:]
    small = TF.resize(img, [max(1, round(h * scale)), max(1, round(w * scale))],
                      interpolation=InterpolationMode.BILINEAR, antialias=True)
    return TF.resize(small, [h, w], interpolation=InterpolationMode.BILINEAR, antialias=True).clamp(0, 1)


def gaussian_noise(img: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(img.shape, generator=generator) * sigma
    return (img + noise).clamp(0, 1)


@dataclass(frozen=True)
class CorruptionSpec:
    """One distortion at one severity. ``kind='clean'`` means no distortion."""

    kind: str
    level: float | None = None
    seed: int = 0

    @property
    def name(self) -> str:
        if self.kind == "clean":
            return "clean"
        level = int(self.level) if float(self.level).is_integer() else self.level
        return f"{self.kind}_{level}"

    def __call__(self, img: torch.Tensor, index: int) -> torch.Tensor:
        if self.kind == "clean":
            return img
        if self.kind == "jpeg":
            return jpeg_compress(img, int(self.level))
        if self.kind == "blur":
            return gaussian_blur(img, float(self.level))
        if self.kind == "resize":
            return resize_round_trip(img, float(self.level))
        if self.kind == "noise":
            return gaussian_noise(img, float(self.level), seed=self.seed + index)
        raise ValueError(f"Unknown corruption kind '{self.kind}'")


def build_corruption_suite(cfg: EvalConfig, seed: int = 0) -> list[CorruptionSpec]:
    suite = [CorruptionSpec("clean")]
    suite += [CorruptionSpec("jpeg", q) for q in cfg.jpeg_quality]
    suite += [CorruptionSpec("blur", s) for s in cfg.blur_sigma]
    suite += [CorruptionSpec("resize", s) for s in cfg.resize_scale]
    suite += [CorruptionSpec("noise", s, seed=seed) for s in cfg.noise_sigma]
    return suite
