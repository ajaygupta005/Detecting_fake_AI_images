"""Heatmap overlays and figure grids."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] heatmap (H, W) onto an RGB image (H, W, 3) in [0, 1]."""
    colored = plt.get_cmap("jet")(heatmap)[..., :3]
    return np.clip((1 - alpha) * image + alpha * colored, 0, 1)


def save_explanation_grid(images: np.ndarray, maps: dict[str, np.ndarray], titles: list[str],
                          path: str | Path) -> None:
    """One row per image: the input, then one overlay per explanation method."""
    n, cols = len(images), 1 + len(maps)
    fig, axes = plt.subplots(n, cols, figsize=(3 * cols, 3 * n), squeeze=False)
    for i in range(n):
        axes[i, 0].imshow(images[i])
        axes[i, 0].set_title(titles[i], fontsize=9)
        for j, (method, heatmaps) in enumerate(maps.items(), start=1):
            axes[i, j].imshow(overlay_heatmap(images[i], heatmaps[i]))
            if i == 0:
                axes[i, j].set_title(method, fontsize=10)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
