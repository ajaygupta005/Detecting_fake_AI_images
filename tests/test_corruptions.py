import torch

from aidetect.config import EvalConfig
from aidetect.evaluation.corruptions import (
    CorruptionSpec,
    build_corruption_suite,
    gaussian_blur,
    jpeg_compress,
    resize_round_trip,
)


def _img():
    torch.manual_seed(0)
    return torch.rand(3, 224, 224)


def test_suite_matches_slide_levels():
    names = [c.name for c in build_corruption_suite(EvalConfig())]
    assert names == ["clean", "jpeg_90", "jpeg_70", "jpeg_50", "blur_1", "blur_2", "blur_3",
                     "resize_0.5", "resize_0.75", "noise_0.01", "noise_0.05"]


def test_all_corruptions_keep_shape_and_range():
    img = _img()
    for spec in build_corruption_suite(EvalConfig()):
        out = spec(img, index=3)
        assert out.shape == img.shape
        assert out.min() >= 0 and out.max() <= 1


def test_stronger_distortion_changes_more():
    img = _img()
    assert (jpeg_compress(img, 50) - img).abs().mean() > (jpeg_compress(img, 90) - img).abs().mean()
    assert (gaussian_blur(img, 3) - img).abs().mean() > (gaussian_blur(img, 1) - img).abs().mean()
    assert (resize_round_trip(img, 0.5) - img).abs().mean() > (resize_round_trip(img, 0.75) - img).abs().mean()


def test_noise_is_reproducible_per_index():
    spec = CorruptionSpec("noise", 0.05, seed=1)
    img = _img()
    assert torch.equal(spec(img, 7), spec(img, 7))
    assert not torch.equal(spec(img, 7), spec(img, 8))
