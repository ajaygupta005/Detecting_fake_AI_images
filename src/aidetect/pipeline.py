"""High-level entry points used by the scripts in ``scripts/``."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config, load_config
from .data import ImageDataset, build_eval_transform, build_loader, build_train_transform, read_manifest
from .data.manifest import sample_per_label
from .engine import Trainer, load_checkpoint, predict
from .evaluation import aggregate_by_group, build_corruption_suite, compute_metrics
from .models import build_model
from .models.detector import count_parameters
from .utils import ensure_dir, get_logger, save_json, seed_everything


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- train
def train(cfg: Config | None, resume_dir: str | Path | None = None) -> Path:
    """Train a new run, or continue ``resume_dir`` from its last.pt (its saved config is used)."""
    if resume_dir is not None:
        run_dir = Path(resume_dir)
        cfg = load_config(run_dir / "config.yaml")
    else:
        run_dir = ensure_dir(Path(cfg.experiment.output_dir)
                             / f"{cfg.experiment.name}_{time.strftime('%Y%m%d_%H%M%S')}")
        cfg.save(run_dir / "config.yaml")
    seed_everything(cfg.experiment.seed)
    log = get_logger("aidetect", run_dir / "train.log")
    device = get_device()
    log.info("Run dir: %s | device: %s", run_dir, torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")

    d = cfg.data
    train_df = read_manifest(d.train_manifest, "train")
    if d.max_train_samples and len(train_df) > d.max_train_samples:
        # Stratified subsample keeps the real/fake balance.
        train_df = sample_per_label(train_df, frac=d.max_train_samples / len(train_df), seed=cfg.experiment.seed)
    val_df = read_manifest(d.train_manifest, "val")
    log.info("Train %d images (%d fake) | val %d images", len(train_df), train_df["label"].sum(), len(val_df))

    train_loader = build_loader(ImageDataset(train_df, build_train_transform(d.img_size, d.crop_padding)),
                                cfg.train.batch_size, True, d.num_workers, cfg.experiment.seed)
    val_loader = build_loader(ImageDataset(val_df, build_eval_transform(d.img_size)),
                              cfg.eval.batch_size, False, d.num_workers, cfg.experiment.seed)

    model = build_model(cfg.model)
    log.info("Model %s: %.1fM parameters", cfg.model.arch, count_parameters(model) / 1e6)
    summary = Trainer(model, cfg, train_loader, val_loader, run_dir, device, log).fit()
    log.info("Training done: %s", summary)
    return run_dir


# --------------------------------------------------------------------------- evaluate
def _evaluate_df(model, df: pd.DataFrame, cfg: Config, device, tag: str, log, video_level: bool) -> list[dict]:
    rows = []
    transform = build_eval_transform(cfg.data.img_size)
    for corruption in build_corruption_suite(cfg.eval, seed=cfg.experiment.seed):
        loader = build_loader(ImageDataset(df, transform, corruption), cfg.eval.batch_size, False,
                              cfg.data.num_workers)
        probs, labels, _ = predict(model, loader, device, cfg.train.amp, desc=f"{tag}/{corruption.name}")
        metrics = compute_metrics(labels, probs, cfg.eval.threshold)
        rows.append({"dataset": tag, "level": "frame" if video_level else "image",
                     "corruption": corruption.name, **metrics})
        if video_level:
            v_labels, v_probs = aggregate_by_group(df["group"].tolist(), labels, probs)
            rows.append({"dataset": tag, "level": "video", "corruption": corruption.name,
                         **compute_metrics(v_labels, v_probs, cfg.eval.threshold)})
        log.info("%-8s %-12s auc %.4f f1 %.4f", tag, corruption.name, metrics["roc_auc"], metrics["f1"])
    return rows


def evaluate(checkpoint: str | Path, cross_manifest: str | None = None, max_samples: int | None = None,
             num_workers: int | None = None) -> pd.DataFrame:
    """Clean + robustness tests on the test split, and the cross-dataset (DFDC) test."""
    checkpoint = Path(checkpoint)
    out_dir = ensure_dir(checkpoint.parent / "eval")
    log = get_logger("aidetect", out_dir / "eval.log")
    device = get_device()
    model, cfg, state = load_checkpoint(checkpoint, device)
    if num_workers is not None:
        cfg.data.num_workers = num_workers
    max_samples = max_samples or cfg.eval.max_samples
    log.info("Evaluating %s (%s, epoch %d)", checkpoint, cfg.model.arch, state["epoch"])

    def _subsample(df: pd.DataFrame) -> pd.DataFrame:
        if max_samples and len(df) > max_samples:
            return df.sample(n=max_samples, random_state=cfg.experiment.seed).reset_index(drop=True)
        return df

    rows = _evaluate_df(model, _subsample(read_manifest(cfg.data.train_manifest, "test")), cfg, device,
                        "test", log, video_level=False)
    cross = cross_manifest or cfg.data.cross_manifest
    if cross and Path(cross).exists():
        rows += _evaluate_df(model, read_manifest(cross), cfg, device, "dfdc", log, video_level=True)
    elif cross:
        log.warning("Cross-dataset manifest %s not found, skipping DFDC", cross)

    results = pd.DataFrame(rows)
    results.insert(0, "model", cfg.model.arch)
    results.to_csv(out_dir / "results.csv", index=False)
    save_json(rows, out_dir / "results.json")
    log.info("Saved %s", out_dir / "results.csv")
    return results


# --------------------------------------------------------------------------- explain
def explain(checkpoint: str | Path, manifest: str | None = None, split: str = "test", n: int = 8,
            seed: int = 0) -> Path:
    """Grad-CAM for the CNN branch and attention rollout for the ViT branch."""
    from .explain import AttentionRollout, GradCAM, save_explanation_grid
    from .explain.gradcam import resnet_target_layer

    checkpoint = Path(checkpoint)
    out_dir = ensure_dir(checkpoint.parent / "explain")
    device = get_device()
    model, cfg, _ = load_checkpoint(checkpoint, device)
    df = read_manifest(manifest or cfg.data.train_manifest, split if manifest is None else None)
    # Half real, half fake.
    df = sample_per_label(df, n_per_label=n // 2, seed=seed)
    dataset = ImageDataset(df, build_eval_transform(cfg.data.img_size))
    images = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)

    maps: dict[str, np.ndarray] = {}
    if model.cnn is not None:
        cam = GradCAM(model, resnet_target_layer(model.cnn))
        maps["Grad-CAM (CNN)"] = cam(images).cpu().numpy()
        cam.remove()
    if model.vit is not None:
        rollout = AttentionRollout(model.vit)
        maps["Attention rollout (ViT)"] = rollout(images, model).cpu().numpy()
        rollout.remove()

    with torch.no_grad():
        probs = torch.sigmoid(model(images)).cpu().numpy()
    titles = [f"{'fake' if y else 'real'} | p(fake)={p:.2f}" for y, p in zip(df["label"], probs)]
    tag = Path(manifest).parent.name if manifest else split
    path = out_dir / f"explain_{tag}.png"
    save_explanation_grid(images.permute(0, 2, 3, 1).cpu().numpy(), maps, titles, path)
    return path


# --------------------------------------------------------------------------- compare
def compare_runs(run_dirs: list[str | Path], out_dir: str | Path) -> pd.DataFrame:
    """Merge eval/results.csv from several runs into one comparison table + plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = ensure_dir(out_dir)
    frames = []
    for run in run_dirs:
        path = Path(run) / "eval" / "results.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run evaluate.py on that run first")
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / "all_results.csv", index=False)

    test = df[df["dataset"] == "test"]
    table = test.pivot_table(index="corruption", columns="model", values="roc_auc", sort=False)
    table.to_csv(out_dir / "robustness_auc.csv")
    summary = df[df["corruption"] == "clean"].pivot_table(
        index=["dataset", "level"], columns="model", values=["roc_auc", "f1", "precision", "recall"])
    summary.to_csv(out_dir / "clean_and_cross_dataset.csv")

    ax = table.plot(kind="bar", figsize=(12, 5), ylim=(0.4, 1.0), rot=45)
    ax.set_ylabel("ROC-AUC (test split)")
    ax.set_title("Robustness to post-processing")
    plt.tight_layout()
    plt.savefig(out_dir / "robustness_auc.png", dpi=150)
    plt.close()
    return table
