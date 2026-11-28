"""Image transforms.

Images enter the models as float tensors in [0, 1]; each backbone applies its
own normalization internally. Training augmentation is flip + crop only, so the
distortions used in the robustness tests (JPEG, blur, resize, noise) stay unseen.
"""

from __future__ import annotations

from torchvision import transforms as T


def build_train_transform(img_size: int, crop_padding: int) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),  # no-op for prepared 224 x 224 data
        # Reflect-pad then crop back: a pure shift, no resampling.
        T.RandomCrop(img_size, padding=crop_padding, padding_mode="reflect"),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])


def build_eval_transform(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])
