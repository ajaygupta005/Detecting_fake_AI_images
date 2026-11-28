import pytest
import torch

from aidetect.config import ModelConfig
from aidetect.explain import AttentionRollout, GradCAM
from aidetect.explain.gradcam import resnet_target_layer
from aidetect.models import HybridDetector, build_model


@pytest.fixture(scope="module")
def hybrid():
    return build_model(ModelConfig(arch="hybrid", pretrained=False)).eval()


@pytest.mark.parametrize("arch,features", [("resnet50", 2048), ("vit_b16", 768)])
def test_single_backbone_output(arch, features):
    model = build_model(ModelConfig(arch=arch, pretrained=False)).eval()
    assert model.backbone.num_features == features
    assert model(torch.rand(2, 3, 224, 224)).shape == (2,)


def test_hybrid_concatenates_2816_features(hybrid):
    assert isinstance(hybrid, HybridDetector)
    assert hybrid.head.net[1].in_features == 2048 + 768
    assert hybrid(torch.rand(2, 3, 224, 224)).shape == (2,)


def test_explanations_have_input_resolution(hybrid):
    images = torch.rand(2, 3, 224, 224)
    cam = GradCAM(hybrid, resnet_target_layer(hybrid.cnn))
    rollout = AttentionRollout(hybrid.vit)
    for maps in (cam(images), rollout(images, hybrid)):
        assert maps.shape == (2, 224, 224)
        assert maps.min() >= 0 and maps.max() <= 1
    cam.remove()
    rollout.remove()


def test_unknown_arch_raises():
    with pytest.raises(ValueError):
        build_model(ModelConfig(arch="vgg"))
