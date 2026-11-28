# Detecting AI-Generated and Manipulated Images Using Deep Learning

DLVA project, Team Deep Thinkers (Ajay Kumar Gupta, Sonu Goyal).

The code compares a **CNN (ResNet-50)**, a **Vision Transformer (ViT-B/16)** and a **hybrid** of the two, all trained with one recipe. Each model is then tested on clean images, on images degraded by JPEG, blur, resize and noise, and on an unseen dataset (DFDC). Grad-CAM and attention rollout show which image regions each model relies on.

## Project layout

```
configs/                 YAML configs (base.yaml holds the shared recipe)
  base.yaml  resnet50.yaml  vit_b16.yaml  hybrid.yaml  smoke.yaml
src/aidetect/            the Python package
  config.py              typed config, YAML inheritance (_base_), CLI overrides
  data/                  manifests, dataset/loader, transforms,
                         140k-faces preparation, DFDC face extraction
  models/                timm backbones, single-backbone and hybrid detectors
  engine/                trainer (AdamW, warmup + cosine, AMP, early stopping), predict, checkpoints
  evaluation/            corruptions (robustness suite), metrics
  explain/               Grad-CAM, attention rollout, overlay figures
  pipeline.py            train / evaluate / explain / compare entry points
  utils/                 logging, seeding, I/O
scripts/                 command-line tools (thin wrappers around pipeline.py)
tests/                   pytest unit tests
data/                    (git-ignored) raw/ and processed/ datasets
outputs/                 (git-ignored) one folder per run
```

## Setup (Windows, NVIDIA GPU)

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Data

Both datasets come from free, public Hugging Face mirrors, so no account or token is needed:

* [`TheKernel01/140k-Real-and-Fake-Faces`](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces): parquet copy of Kaggle's 140k Real and Fake Faces, same 100k / 20k / 20k split
* [`191fa07121/deepfake-detection-challenge`](https://huggingface.co/datasets/191fa07121/deepfake-detection-challenge): copy of Kaggle's DFDC `train_sample_videos` (400 labelled videos: 77 real, 323 fake)

```powershell
python scripts/download_data.py --what faces140k          # about 4.0 GB of parquet
python scripts/download_data.py --what dfdc               # all 77 real + 77 random fake videos, about 1.7 GB
python scripts/prepare_faces140k.py                       # 224x224, JPEG q95, manifest.csv
python scripts/prepare_dfdc.py --frames-per-video 10      # face crops, video id kept in `group`
```

`--source kaggle` downloads the original Kaggle copies instead. That needs a token at `%USERPROFILE%\.kaggle\kaggle.json` and, for DFDC, accepting the competition rules.

| Dataset | Use | Contents after preparation |
|---|---|---|
| 140k Real and Fake Faces | train / val / test | 100k / 20k / 20k, half real (FFHQ), half fake (StyleGAN) |
| DFDC sample subset | cross-dataset test only | face crops from 77 real and 77 fake videos, video id in `group` |

Both datasets are re-saved as JPEG at the **same quality (95)**, so the file format and compression level cannot act as a shortcut (the B-Free lesson).

## Training recipe (identical for all models)

| Setting | Value |
|---|---|
| Input | 224 x 224 RGB in [0, 1]; each backbone applies its own pretrained normalization |
| Augmentation | random horizontal flip and random crop (reflect-pad 16 px, then crop back) only |
| Optimizer | AdamW, lr 1e-4, weight decay 0.05 (none on biases and norms) |
| Schedule | 1 epoch linear warmup, then cosine decay |
| Batch | effective 64 (ResNet 64x1, ViT 32x2, hybrid 16x4 via gradient accumulation) |
| Loss | BCE with logits, one logit, fake = positive class |
| Stopping | early stopping on validation ROC-AUC, patience 3, max 10 epochs |
| Head | the same MLP head (dropout, 512 hidden, GELU) on every model |
| Precision | mixed precision (fp16) on GPU |

Models:

* **ResNet-50** (`resnet50.tv_in1k`, about 25M parameters): 2048-d pooled feature
* **ViT-B/16** (`vit_base_patch16_224.augreg_in21k_ft_in1k`, about 86M parameters): 768-d CLS token
* **Hybrid**: both backbones see the same image, and the 2048 + 768 = 2816-d features are concatenated and passed to the MLP. Both backbones are fine-tuned.

## Running

```powershell
python scripts/train.py --config configs/resnet50.yaml
python scripts/evaluate.py --checkpoint outputs/runs/resnet50_<time>/best.pt
python scripts/explain.py  --checkpoint outputs/runs/resnet50_<time>/best.pt

# everything for all three models, then the comparison table and plot:
.\scripts\run_all.ps1
# a quicker run on a 20k-image subset:
.\scripts\run_all.ps1 data.max_train_samples=20000
```

Any config value can be overridden from the command line, for example `--set train.epochs=5 train.lr=5e-5`.

### Outputs per run (`outputs/runs/<model>_<time>/`)

* `config.yaml`, `train.log`, `history.csv` (per-epoch loss and validation metrics)
* `best.pt` (best validation ROC-AUC), `last.pt`, `train_summary.json`
* `eval/results.csv`: precision, recall, F1, ROC-AUC, accuracy and AP for the clean test split, each of the 10 distortions, and DFDC at frame and video level
* `explain/explain_test.png`, `explain/explain_dfdc.png`: Grad-CAM and/or attention rollout overlays

`scripts/compare_runs.py` writes `outputs/comparison/robustness_auc.csv`, `clean_and_cross_dataset.csv` and `robustness_auc.png`.

## Robustness suite (test time only)

| Distortion | Levels |
|---|---|
| JPEG quality | 90, 70, 50 |
| Gaussian blur sigma | 1, 2, 3 |
| Resize round trip (down, then back to 224) | 0.5x, 0.75x |
| Gaussian noise sigma (pixels in [0, 1]) | 0.01, 0.05 |

## Smoke test (no downloads)

```powershell
python scripts/make_smoke_data.py
python scripts/prepare_faces140k.py --src data/smoke/raw --out data/smoke/faces140k
python scripts/train.py --config configs/smoke.yaml --set model.arch=hybrid
```

## Notes

* DFDC faces are found with OpenCV's built-in Haar cascade (largest face per frame, 1.3x margin). Frames with no detected face are skipped.
* The DFDC sample has more fake than real videos, so `prepare_dfdc.py` balances them by default (`--no-balance` keeps them all).
* Measured training speed on the RTX 3050 Laptop GPU (6 GB), fp16. A full epoch over 100k images, before data-loading overhead:

  | Model | Batch | Speed | Peak GPU memory | Time per epoch |
  |---|---|---|---|---|
  | ResNet-50 | 64 | ~190 img/s | 3.0 GB | ~9 min |
  | ViT-B/16 | 32 | ~80 img/s | 3.2 GB | ~21 min |
  | Hybrid | 16 | ~48 img/s | 3.2 GB | ~35 min |

  With early stopping (at most 10 epochs), all three models take roughly 8 to 11 hours in total. Use `data.max_train_samples=20000` for a first pass of about a fifth of that time.
* DFDC face detection uses OpenCV's Haar cascade, which OpenCV 5 removed, so OpenCV is pinned below 5.
