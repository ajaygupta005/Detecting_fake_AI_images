"""Typed experiment configuration loaded from YAML.

A config file may inherit from another with ``_base_: other.yaml``; values are
deep-merged. Command-line overrides use dotted keys, e.g. ``train.lr=3e-4``.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str = "debug"
    output_dir: str = "outputs/runs"
    seed: int = 42


@dataclass
class DataConfig:
    train_manifest: str = "data/processed/faces140k/manifest.csv"
    cross_manifest: str | None = "data/processed/dfdc/manifest.csv"
    img_size: int = 224
    crop_padding: int = 16
    num_workers: int = 4
    max_train_samples: int | None = None


@dataclass
class ModelConfig:
    arch: str = "resnet50"  # resnet50 | vit_b16 | hybrid
    pretrained: bool = True
    cnn_backbone: str = "resnet50.tv_in1k"
    vit_backbone: str = "vit_base_patch16_224.augreg_in21k_ft_in1k"
    head_hidden: int = 512
    dropout: float = 0.3
    grad_checkpointing: bool = False


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    accum_steps: int = 2
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    amp: bool = True
    patience: int = 3
    clip_grad_norm: float | None = 1.0
    max_steps_per_epoch: int | None = None
    log_every: int = 100


@dataclass
class EvalConfig:
    batch_size: int = 64
    threshold: float = 0.5
    jpeg_quality: list[int] = field(default_factory=lambda: [90, 70, 50])
    blur_sigma: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0])
    resize_scale: list[float] = field(default_factory=lambda: [0.5, 0.75])
    noise_sigma: list[float] = field(default_factory=lambda: [0.01, 0.05])
    max_samples: int | None = None


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def _deep_merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("_base_", None)
    if base is None:
        return raw
    return _deep_merge(_read_yaml((path.parent / base).resolve()), raw)


def _build(cls: type, values: dict, prefix: str = "") -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"Unknown config key(s) under '{prefix or 'root'}': {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = known[name].default_factory() if callable(known[name].default_factory) else None
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value, f"{prefix}{name}.")
        else:
            kwargs[name] = _coerce(value, str(known[name].type), f"{prefix}{name}")
    return cls(**kwargs)


def _coerce(value: Any, annotation: str, key: str) -> Any:
    """YAML 1.1 reads '3e-4' as a string; convert scalars to the declared type."""
    if not isinstance(value, str):
        return value
    for type_name, convert in (("float", float), ("int", int)):
        if annotation.split(" | ")[0] == type_name or annotation.startswith(f"list[{type_name}]"):
            try:
                return convert(value)
            except ValueError as err:
                raise ValueError(f"Config key '{key}' expects {type_name}, got '{value}'") from err
    return value


def _apply_override(values: dict, override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override must look like key.sub=value, got '{override}'")
    key, raw_value = override.split("=", 1)
    node = values
    parts = key.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(raw_value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a YAML config (with inheritance), then apply dotted CLI overrides."""
    values: dict = _read_yaml(Path(path).resolve()) if path else {}
    for override in overrides or []:
        _apply_override(values, override)
    return _build(Config, values)


def config_from_dict(values: dict) -> Config:
    return _build(Config, copy.deepcopy(values))
