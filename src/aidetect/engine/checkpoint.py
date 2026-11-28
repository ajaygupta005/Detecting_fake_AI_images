"""Save and restore models together with the config that built them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..config import Config, config_from_dict
from ..models import build_model


def save_checkpoint(path: str | Path, model: nn.Module, cfg: Config, epoch: int, metrics: dict[str, Any],
                    trainer: dict | None = None) -> None:
    """``trainer`` (optimizer / scheduler / early-stopping state) is stored in last.pt for resuming."""
    state = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch, "metrics": metrics}
    if trainer is not None:
        state["trainer"] = trainer
    tmp = Path(path).with_suffix(".tmp")
    torch.save(state, tmp)  # write then rename, so an interruption never leaves a half-written checkpoint
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, Config, dict]:
    """Rebuild the model from the stored config and load its weights.

    Pretrained weights are not downloaded again: the checkpoint already holds them.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(state["config"])
    cfg.model.pretrained = False
    cfg.model.grad_checkpointing = False
    model = build_model(cfg.model)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, cfg, state
