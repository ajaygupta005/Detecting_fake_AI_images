from pathlib import Path

import numpy as np
import pytest

from aidetect.config import load_config
from aidetect.evaluation.metrics import aggregate_by_group, compute_metrics

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name,arch,effective_batch", [("resnet50", "resnet50", 64), ("vit_b16", "vit_b16", 64),
                                                        ("hybrid", "hybrid", 64)])
def test_configs_share_one_recipe(name, arch, effective_batch):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    assert cfg.model.arch == arch
    assert cfg.train.batch_size * cfg.train.accum_steps == effective_batch
    assert cfg.train.lr == 1e-4 and cfg.train.patience == 3


def test_cli_overrides_and_unknown_keys():
    cfg = load_config(CONFIGS / "resnet50.yaml", ["train.lr=3e-4", "data.max_train_samples=100"])
    assert cfg.train.lr == 3e-4 and cfg.data.max_train_samples == 100
    with pytest.raises(KeyError):
        load_config(CONFIGS / "resnet50.yaml", ["train.learning_rate=1"])


def test_metrics_perfect_and_group_mean():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(labels, probs)
    assert m["roc_auc"] == 1.0 and m["f1"] == 1.0
    g_labels, g_probs = aggregate_by_group(["a", "a", "b", "b"], labels, probs)
    assert list(g_labels) == [0, 1] and np.allclose(g_probs, [0.15, 0.85])
