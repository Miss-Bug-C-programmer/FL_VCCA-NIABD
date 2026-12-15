"""CPU tests for synthetic inputs only. No private samples or test labels."""
import json
import math

import pytest
import torch
from torch import nn

from model_factory import build_model
from purify_synthesis import SynthesisConfig, _confusion, _contrast, _views, synthesize


def normalize(x):
    return x * 2 - 1


@pytest.mark.fast
def test_default_budget_and_validation():
    cfg = SynthesisConfig()
    assert (cfg.batch_size * cfg.batches, cfg.steps, cfg.confusion) == (1024, 400, 0.005)
    for kwargs in (dict(steps=0), dict(temperature=0.0), dict(confusion=float("nan")),
                   dict(batch_size=1), dict(confusion_reduction="bad")):
        with pytest.raises(ValueError):
            SynthesisConfig(**kwargs)


@pytest.mark.fast
def test_confusion_paper_and_code():
    x = torch.ones(3, 10)
    assert _confusion(x, "sum").item() == pytest.approx(10 - math.log(10))
    assert _confusion(x, "mean").item() == pytest.approx(1 - math.log(10))


@pytest.mark.fast
def test_view_gradients_and_bounds():
    x = torch.rand(6, 3, 32, 32, requires_grad=True)
    for crop in _views(x):
        assert crop.shape == x.shape and 0 <= crop.min() <= crop.max() <= 1
        grad = torch.autograd.grad(crop.sum(), x)[0]
        assert grad.flatten(1).sum(1).min() > 0


@pytest.mark.fast
def test_contrast_separates_cached_mean_and_stops_key_gradients():
    pairs = torch.randn(6, 2, 3, requires_grad=True)
    loss = _contrast(pairs[:2], pairs[2:].detach(), nn.Identity(), temperature=0.1)
    q, k = nn.functional.normalize(pairs, dim=2).unbind(1)
    terms = nn.functional.cross_entropy(q @ k.T / 0.1, torch.arange(6), reduction="none")
    torch.testing.assert_close(loss, terms[:2].mean() + terms[2:].mean())
    loss.backward()
    assert pairs.grad[:, 0].abs().sum() > 0
    assert not pairs.grad[:, 1].any()
    assert not pairs.grad[2:].any()


@pytest.mark.fast
def test_invalid_model_and_hook_cleanup():
    model = nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    options = dict(config=SynthesisConfig.smoke(), normalize=normalize, device="cpu")
    with pytest.raises(ValueError, match="frozen"):
        synthesize(model, **options)
    model.eval().requires_grad_(False)
    with pytest.raises(ValueError, match="10 logits"):
        synthesize(model, **options)
    assert not model[0]._forward_pre_hooks


@pytest.mark.cpu_integration
@pytest.mark.parametrize("arch", ["small_cnn", "resnet18_v2"])
def test_synthetic_batches_preserve_reference_and_produce_finite_inputs(arch):
    model = build_model(arch, dataset_name="cifar10", device="cpu").eval().requires_grad_(False)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    options = dict(config=SynthesisConfig.smoke(), normalize=normalize, device="cpu")
    torch.manual_seed(30)
    images, info = synthesize(model, **options)
    json.dumps(info, allow_nan=False)
    assert images.shape == (16, 3, 32, 32) and images.device.type == "cpu"
    assert 0 <= images.min() < images.max() <= 1 and not images.requires_grad
    torch.testing.assert_close(images * 255, (images * 255).round())
    assert info["n_images"] == 16 and len(info["best_per_batch"]) == 2
    assert all(not m._forward_pre_hooks for m in model.modules())
    for key, value in model.state_dict().items():
        assert torch.equal(value, original[key])
    if arch == "small_cnn":
        torch.manual_seed(30)
        again, repeat = synthesize(model, **options)
        assert torch.equal(images, again) and repeat == info
