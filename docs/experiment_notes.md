# Experiment notes for the end-semester presentation

Running record of what was built, how it was trained, and what came out. Source
material for the final slides; the mid-semester deck is
`C:\Users\ajayk\Downloads\Mid_Term_Presentation_Deep_Thinkers_Final.pptx` (13 slides).

## 1. What changed since mid-sem (say this on a slide)

| Mid-sem plan | What we actually did | Why |
|---|---|---|
| Kaggle 140k Real and Fake Faces | Same dataset, from a public Hugging Face mirror (`TheKernel01/140k-Real-and-Fake-Faces`), same 100k / 20k / 20k split | No Kaggle account needed |
| "DFDC frames" | DFDC `train_sample_videos` mirror (`191fa07121/deepfake-detection-challenge`): all 77 real + 77 random fake videos, 10 frames each, 1,530 face crops | Full DFDC is ~470 GB; sample is balanced so AUC/F1 are meaningful |
| Face crops | OpenCV **YuNet** face detector (OpenCV model zoo); Haar cascade first tried and rejected | Haar gave about 1 in 5 non-face crops (fabric, posters, walls); YuNet: 32/32 checked crops were faces |
| Kaggle / Colab GPU | Local **NVIDIA RTX 3050 Laptop GPU, 6 GB VRAM** | Available, no session limits |
| Head not specified | **Same MLP head** (dropout 0.3, 512 hidden, GELU) on all three models | Isolates the effect of the backbone |

## 2. Implementation

* Modular PyTorch + timm package (`src/aidetect`): config, data, models, engine, evaluation, explain. Scripts in `scripts/`, 14 unit tests in `tests/`.
* Backbones: `resnet50.tv_in1k` (ImageNet, torchvision weights, as in Wang et al.), `vit_base_patch16_224.augreg_in21k_ft_in1k`.
* Hybrid: same 224 x 224 image to both, 2048-d + 768-d = 2816-d concat, MLP, both backbones fine-tuned. 110.7M parameters.
* Each backbone normalizes its own input (ResNet ImageNet mean/std, ViT 0.5/0.5), so one image tensor feeds both.

## 3. Training setup (identical for all models)

| Item | Setting |
|---|---|
| Input | 224 x 224, every image re-saved as JPEG q95 (real and fake alike: no format shortcut) |
| Augmentation | horizontal flip + random crop (reflect-pad 16 px, crop back: pure shift, no resampling) only |
| Optimizer | AdamW, lr 1e-4, weight decay 0.05 (none on biases / norms / ViT tokens) |
| Schedule | 1 epoch linear warmup, cosine decay, max 10 epochs |
| Early stopping | validation ROC-AUC, patience 3 |
| Loss | BCE with logits, fake = positive class |
| Precision | mixed precision (fp16, Tensor Cores) |
| Effective batch | 64 for all: ResNet 64 x 1, ViT 32 x 2, hybrid 16 x 4 (gradient accumulation) |

### Hardware and cost (measured)

| Model | Params | Batch | Train speed | Peak VRAM | Time / epoch (100k) |
|---|---|---|---|---|---|
| ResNet-50 | 24.6M | 64 | ~190 img/s | 3.0 GB | ~10 min |
| ViT-B/16 | ~86M + head | 32 | ~80 img/s | 3.2 GB | ~21 min (est.) |
| Hybrid | 110.7M | 16 | ~48 img/s | 3.2 GB | ~35 min (est.) |

* 6 GB VRAM is why per-step batch sizes differ and why ViT-L/14 (the CLIP model in paper 2, 303M params) was not used.
* Hybrid at batch 32 needed 4.9 GB; gradient checkpointing was not needed at batch 16.

### Engineering issues hit (good for a "challenges" slide)

1. YAML read `3e-4` as a string: config now casts values to declared types (caught by a unit test).
2. OpenCV 5 removed the Haar face detector: pinned OpenCV < 5, then moved to YuNet anyway.
3. Windows PowerShell 5.1 treated Python warnings on stderr as fatal errors: pipeline now checks exit codes.
4. Training was killed when the controlling session ended: added resumable checkpoints (optimizer, scheduler, early-stopping state, atomic writes) and a detached launcher.
5. ResNet-50 was resumed after epoch 4 from a checkpoint saved before optimizer state was stored: AdamW moments restarted at epoch 5, LR schedule continued correctly. Best model is epoch 2, so this does not affect the reported model.

## 4. Results so far

### ResNet-50 training (run `outputs/runs/resnet50_20261127_200330`)

| Epoch | Train loss | Val ROC-AUC | Val F1 |
|---|---|---|---|
| 1 | 0.159 | 0.9979 | 0.972 |
| 2 | 0.040 | **0.9999** | 0.995 |
| 3 | 0.026 | 0.9997 | 0.990 |
| 4 | 0.019 | 0.9999 | 0.995 |
| 5 | 0.012 | 0.9999 | 0.995 |

Early stopping after epoch 5; best = epoch 2.

### ResNet-50 robustness (test split, 20k images) - complete

| Condition | ROC-AUC | F1 |
|---|---|---|
| Clean | 0.9999 | 0.995 |
| JPEG q90 / q70 / q50 | 0.9994 / 0.9865 / 0.9407 | 0.979 / 0.921 / 0.869 |
| Blur sigma 1 / 2 / 3 | 0.9175 / 0.6649 / 0.5892 | 0.053 / 0.000 / 0.000 |
| Resize 0.75x / 0.5x | 0.9783 / 0.8362 | 0.640 / 0.001 |
| Noise sigma 0.01 / 0.05 | 0.9976 / 0.9030 | 0.976 / 0.800 |

### ResNet-50 cross-dataset (DFDC, 1,530 frames / 154 videos)

| Level | ROC-AUC | F1 | Accuracy |
|---|---|---|---|
| Frame | 0.4948 | 0.000 | 0.501 |
| Video | 0.4933 | 0.000 | 0.500 |

Chance level: the model predicts every DFDC face as real (recall 0). It learned StyleGAN-specific
traces, which face swaps on real video do not contain. Under distortions DFDC AUC moves between
0.47 and 0.66, still near chance.

### ResNet-50 Grad-CAM (test split)

Fake faces: heat concentrated on the central face (mouth, cheeks, nose, teeth), where StyleGAN
texture artifacts are typical. Real faces: weak, scattered or near-empty maps (p(fake) = 0.00).

### ViT-B/16 training (run `outputs/runs/vit_b16_20261128_101033`) - complete

Started 2026-11-28 10:10. Same data, 10 epochs max, batch 32 with 2-step gradient
accumulation (effective 64), lr 1e-4, 1 warmup epoch, AMP, early stopping patience 3.

| Epoch | Train loss | Val ROC-AUC | Val F1 | Val accuracy |
|---|---|---|---|---|
| 1 | 0.153 | 0.9975 | 0.972 | 0.972 |
| 2 | 0.109 | 0.9980 | 0.971 | 0.970 |
| 3 | 0.075 | 0.9990 | 0.984 | 0.985 |
| 4 | 0.055 | 0.9993 | 0.988 | 0.988 |
| 5 | 0.038 | 0.9996 | 0.987 | 0.987 |
| 6 | 0.022 | 0.9998 | 0.993 | 0.993 |
| 7 | 0.011 | 0.99995 | 0.997 | 0.997 |
| 8 | 0.005 | 0.99998 | 0.999 | 0.999 |
| 9 | 0.002 | 0.99999 | 0.999 | 0.999 |
| 10 | 0.0007 | **0.99999** | 0.999 | 0.999 |

Ran all 10 epochs (improved every epoch, early stopping never triggered); finished 13:57,
about 3 h 47 min in total. Best = epoch 10.

### ViT-B/16 robustness (test split, 20k images) vs ResNet-50

| Condition | ViT AUC | ViT F1 | ResNet AUC | ResNet F1 |
|---|---|---|---|---|
| Clean | 1.0000 | 0.999 | 0.9999 | 0.995 |
| JPEG q90 / q70 / q50 | 1.0000 / 1.0000 / 0.9999 | 0.998 / 0.997 / 0.995 | 0.9994 / 0.9865 / 0.9407 | 0.979 / 0.921 / 0.869 |
| Blur sigma 1 / 2 / 3 | 0.9999 / 0.9981 / 0.9806 | 0.993 / 0.828 / 0.364 | 0.9175 / 0.6649 / 0.5892 | 0.053 / 0.000 / 0.000 |
| Resize 0.5x / 0.75x | 0.9997 / 0.9999 | 0.981 / 0.996 | 0.8362 / 0.9783 | 0.001 / 0.640 |
| Noise sigma 0.01 / 0.05 | 1.0000 / 0.9996 | 0.999 / 0.965 | 0.9976 / 0.9030 | 0.976 / 0.800 |

### ViT-B/16 cross-dataset (DFDC frames)

Clean frame AUC 0.5825 (F1 0.02) vs ResNet 0.4948. Under distortions 0.58 to 0.63. Slightly above
chance but still not usable; nearly every DFDC face is still called real.

Compute cost (for the efficiency slide): ViT-B/16 trains at ~77 img/s on the RTX 3050 6 GB,
about 22 min per epoch, against ~167 img/s and ~10 min per epoch for ResNet-50: roughly 2.2x
slower. VRAM 5.5 of 6 GB in use, GPU at 100% and 86 C during training.

After 3 epochs the ViT is slightly behind ResNet-50 in-distribution (0.9990 vs 0.9999 val AUC),
which is expected and not the interesting comparison: both are near saturation. The question
for the ViT is robustness and DFDC transfer.

ViT DFDC noise sigma 0.01 / 0.05: AUC 0.5824 / 0.5907. ViT explain figures done (14:29).

### Hybrid (ResNet-50 + ViT-B/16) training (run `outputs/runs/hybrid_20261128_142929`) - complete

Started 14:29, about 35 min per epoch (~51 img/s, 5.5 GB VRAM).

| Epoch | Train loss | Val ROC-AUC | Val F1 |
|---|---|---|---|
| 1 | 0.135 | 0.9971 | 0.962 |
| 2 | 0.061 | 0.9997 | 0.992 |
| 3 | 0.030 | **0.9999** | 0.993 |

| 4 | 0.020 | 0.99993 | 0.991 |
| 5 | 0.015 | 0.99997 | 0.997 |
| 6 | 0.009 | 0.99996 | 0.998 |
| 7 | 0.005 | 0.99998 | 0.998 |
| 8 | 0.002 | 0.999995 | 0.999 |
| 9 | 0.001 | 0.999998 | 0.999 |
| 10 | 0.0008 | **0.999998** | 0.999 |

All 10 epochs, best = epoch 10, training finished ~20:00 (about 5.5 h). Whole pipeline ALL DONE 20:55.

## 4b. Final comparison (all three models, test split ROC-AUC; `outputs/comparison/`)

| Condition | ResNet-50 | ViT-B/16 | Hybrid |
|---|---|---|---|
| Clean | 0.9999 | 1.0000 | 1.0000 |
| JPEG q90 / q70 / q50 | 0.9994 / 0.9865 / 0.9407 | 1.0000 / 1.0000 / 0.9999 | 1.0000 / 0.9923 / 0.9847 |
| Blur sigma 1 / 2 / 3 | 0.9175 / 0.6649 / 0.5892 | 0.9999 / 0.9981 / 0.9806 | 0.9898 / 0.8526 / 0.7913 |
| Resize 0.5x / 0.75x | 0.8362 / 0.9783 | 0.9997 / 0.9999 | 0.9702 / 0.9988 |
| Noise sigma 0.01 / 0.05 | 0.9976 / 0.9030 | 1.0000 / 0.9996 | 0.9999 / 0.9383 |
| DFDC frame AUC | 0.4948 | **0.5825** | 0.5129 |
| DFDC video AUC | 0.4933 | **0.5649** | 0.5114 |
| Test F1 (clean) | 0.995 | 0.999 | 0.999 |
| Training time | ~1 h (5 ep) | ~3.8 h (10 ep) | ~5.5 h (10 ep) |

Hybrid F1 under distortion: blur sigma 1 0.20, sigma 2/3 0.00, resize 0.5x 0.05, JPEG q50 0.82 (threshold shift, like ResNet).
Note: legend in robustness_auc.png covers the blur_2 bars; move it outside before using on a slide.
Final numbers: `outputs/runs/<run>/eval/results.csv`, `outputs/comparison/`.

## 5. Observations to discuss (update as results arrive)

* **Clean accuracy is saturated** (val ROC-AUC 0.9999 by epoch 2): StyleGAN faces are easy in-distribution. The interesting results are robustness and cross-dataset, as the research gap predicted.
* **Blur hurts far more than JPEG.** Blur removes the high-frequency upsampling artifacts the CNN depends on.
* **Threshold shift:** at blur sigma 1, ROC-AUC is still 0.92 but F1 is 0.05. The model still ranks fakes above reals, but every score drops below 0.5, so it calls almost everything real. This is why we report AUC and F1, not accuracy alone.
* **Resize 0.5x hurts much more than 0.75x** (AUC 0.84 vs 0.98): stronger downsampling destroys more of the fine detail.
* **Noise is the mildest distortion** at sigma 0.01 (AUC 0.998).
* **ResNet-50 does not generalize to DFDC at all** (AUC ~0.49, every face called real). Strongest evidence for the research gap: in-distribution 0.9999 vs cross-dataset chance. Note DFDC is a different manipulation type (face swaps in compressed video frames) from StyleGAN full synthesis.
* **Key result: the ViT is far more robust than the CNN.** Blur sigma 2: ViT AUC 0.998 vs ResNet 0.665. Resize 0.5x: 0.9997 vs 0.836. JPEG q50: 0.9999 vs 0.941. Likely reason: the ViT relies on more global, lower-frequency evidence rather than only the fine high-frequency upsampling traces the CNN uses. Same data, head and recipe, so the backbone is the difference.
* The ViT still shows threshold shift at strong blur (sigma 3: AUC 0.98, F1 0.36), but much milder than the CNN.
* ViT transfers slightly better to DFDC (0.58 vs 0.49 frame AUC) but both fail: robustness to distortions is not the same as generalization to a new manipulation type.
* Cost: the ViT took about 3.8 h for 10 epochs vs about 1 h for ResNet's 5.
* **Hybrid sits between the two, it did not beat the ViT.** It inherits part of the CNN's blur and resize weakness (blur sigma 2: 0.85 vs ViT 0.998). Likely reason: with naive concatenation the head leans on the CNN's high-frequency features, which are the easiest shortcut on clean training data, and those vanish under blur. Fusion helps over ResNet alone but hurts relative to the ViT alone.
* **Ranking on robustness: ViT-B/16 > hybrid > ResNet-50.** Ranking on cost: ResNet < ViT < hybrid. The ViT is the best trade-off.
* **No model generalizes to DFDC** (frame AUC 0.49 / 0.58 / 0.51). The research gap stands: training on one generator (StyleGAN) does not transfer to face swaps.
* Future work: train-time blur/JPEG augmentation (as in B-Free / Wang et al.), feature dropout or gated fusion so the hybrid cannot over-rely on the CNN branch, multi-source training including face swaps.

## 6. Figures available for slides

* `outputs/runs/<run>/explain/explain_test.png`, `explain_dfdc.png`: Grad-CAM / attention rollout, 4 real + 4 fake
* `outputs/comparison/robustness_auc.png`: ROC-AUC per distortion, all three models
* `outputs/dfdc_sample_sheet_yunet.jpg` vs `outputs/dfdc_sample_sheet.jpg`: YuNet vs Haar crops
* `outputs/runs/<run>/history.csv`: training curves
