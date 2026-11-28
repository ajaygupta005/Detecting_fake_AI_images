"""Training loop shared by all three models (slide 11).

AdamW, linear warmup then cosine decay, mixed precision, gradient accumulation,
and early stopping on validation ROC-AUC.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import Config
from ..evaluation.metrics import compute_metrics
from ..utils.io import save_json
from .checkpoint import save_checkpoint
from .predict import predict


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW without weight decay on biases, norm layers and ViT tokens."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith((".cls_token", ".pos_embed")):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr
    )


def warmup_cosine(total_steps: int, warmup_steps: int) -> callable:
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return schedule


class Trainer:
    def __init__(self, model: nn.Module, cfg: Config, train_loader: DataLoader, val_loader: DataLoader,
                 run_dir: Path, device: torch.device, logger: logging.Logger):
        self.model = model.to(device)
        self.cfg = cfg
        self.tcfg = cfg.train
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.run_dir = run_dir
        self.device = device
        self.log = logger

        self.steps_per_epoch = len(train_loader)
        if self.tcfg.max_steps_per_epoch:
            self.steps_per_epoch = min(self.steps_per_epoch, self.tcfg.max_steps_per_epoch)
        updates_per_epoch = math.ceil(self.steps_per_epoch / self.tcfg.accum_steps)
        total_updates = updates_per_epoch * self.tcfg.epochs
        warmup_updates = int(updates_per_epoch * self.tcfg.warmup_epochs)

        self.optimizer = build_optimizer(model, self.tcfg.lr, self.tcfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, warmup_cosine(total_updates, warmup_updates))
        self.use_amp = self.tcfg.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.criterion = nn.BCEWithLogitsLoss()

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        start = time.time()
        for step, (images, labels, _) in enumerate(self.train_loader):
            if step >= self.steps_per_epoch:
                break
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                loss = self.criterion(self.model(images), labels)
            self.scaler.scale(loss / self.tcfg.accum_steps).backward()

            last_step = step + 1 == self.steps_per_epoch
            if (step + 1) % self.tcfg.accum_steps == 0 or last_step:
                if self.tcfg.clip_grad_norm:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.clip_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            running += loss.item() * images.size(0)
            seen += images.size(0)
            if (step + 1) % self.tcfg.log_every == 0:
                rate = seen / (time.time() - start)
                self.log.info("epoch %d step %d/%d loss %.4f lr %.2e %.0f img/s", epoch, step + 1,
                              self.steps_per_epoch, running / seen, self.scheduler.get_last_lr()[0], rate)
        return running / max(1, seen)

    def _trainer_state(self, epoch: int, best_auc: float, best_epoch: int, bad_epochs: int) -> dict:
        return {"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(), "epoch": epoch, "best_auc": best_auc,
                "best_epoch": best_epoch, "bad_epochs": bad_epochs}

    def _resume(self) -> tuple[int, float, int, int, list[dict]]:
        """Continue from ``last.pt`` in the run dir, if present.

        Checkpoints written before trainer state was saved hold only weights; then
        the AdamW moments start fresh and the LR schedule is fast-forwarded.
        """
        last = self.run_dir / "last.pt"
        if not last.exists():
            return 1, -1.0, -1, 0, []
        state = torch.load(last, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        history = pd.read_csv(self.run_dir / "history.csv").to_dict("records")
        done = state["epoch"]
        history = [row for row in history if row["epoch"] <= done]
        if "trainer" in state:
            t = state["trainer"]
            self.optimizer.load_state_dict(t["optimizer"])
            self.scheduler.load_state_dict(t["scheduler"])
            self.scaler.load_state_dict(t["scaler"])
            best_auc, best_epoch, bad_epochs = t["best_auc"], t["best_epoch"], t["bad_epochs"]
        else:
            self.log.warning("last.pt has no optimizer state: AdamW moments restart, LR schedule fast-forwarded")
            for _ in range(math.ceil(self.steps_per_epoch / self.tcfg.accum_steps) * done):
                self.scheduler.step()
            aucs = [row["val_roc_auc"] for row in history]
            best_epoch = int(history[aucs.index(max(aucs))]["epoch"])
            best_auc = max(aucs)
            bad_epochs = done - best_epoch
        self.log.info("Resuming after epoch %d (best val ROC-AUC %.4f at epoch %d)", done, best_auc, best_epoch)
        return done + 1, best_auc, best_epoch, bad_epochs, history

    def fit(self) -> dict:
        start_epoch, best_auc, best_epoch, bad_epochs, history = self._resume()
        if bad_epochs >= self.tcfg.patience:
            start_epoch = self.tcfg.epochs + 1  # had already stopped early
        for epoch in range(start_epoch, self.tcfg.epochs + 1):
            epoch_start = time.time()
            train_loss = self._train_one_epoch(epoch)
            probs, labels, _ = predict(self.model, self.val_loader, self.device, self.tcfg.amp, desc="val")
            val = compute_metrics(labels, probs, self.cfg.eval.threshold)
            row = {"epoch": epoch, "train_loss": train_loss, "seconds": time.time() - epoch_start,
                   **{f"val_{k}": v for k, v in val.items()}}
            history.append(row)
            pd.DataFrame(history).to_csv(self.run_dir / "history.csv", index=False)
            self.log.info("epoch %d | train_loss %.4f | val_auc %.4f | val_f1 %.4f | %.0fs", epoch, train_loss,
                          val["roc_auc"], val["f1"], row["seconds"])

            auc = val["roc_auc"] if not math.isnan(val["roc_auc"]) else -1.0
            improved = auc > best_auc
            if improved:
                best_auc, best_epoch, bad_epochs = auc, epoch, 0
                save_checkpoint(self.run_dir / "best.pt", self.model, self.cfg, epoch, val)
                self.log.info("New best val ROC-AUC %.4f, saved best.pt", auc)
            else:
                bad_epochs += 1
            save_checkpoint(self.run_dir / "last.pt", self.model, self.cfg, epoch, val,
                            trainer=self._trainer_state(epoch, best_auc, best_epoch, bad_epochs))
            if bad_epochs >= self.tcfg.patience:
                self.log.info("Early stopping: no improvement for %d epochs", bad_epochs)
                break

        summary = {"best_epoch": best_epoch, "best_val_roc_auc": best_auc, "epochs_run": len(history)}
        save_json(summary, self.run_dir / "train_summary.json")
        return summary
