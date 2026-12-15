"""Invariant checks for the data-free FD postprocessor."""

import copy
from dataclasses import replace
import json
import math
import random

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

import fedpurify_fd as fp
from model_factory import build_model


def _capture_rng():
    return torch.get_rng_state(), np.random.get_state(), random.getstate()


def _same_rng(before):
    torch_state, np_state, py_state = before
    assert torch.equal(torch_state, torch.get_rng_state())
    now = np.random.get_state()
    assert now[0] == np_state[0] and now[2:] == np_state[2:]
    assert np.array_equal(now[1], np_state[1])
    assert random.getstate() == py_state


@pytest.mark.fast
@pytest.mark.parametrize("profile,c,s,policy", [
    ("code", 0., 1., "fixed-0"),
    ("appendix", 0.005, 0.1, "scan"),
    ("paper", 0.05, 0.5, "scan"),
])
def test_presets_distinguish_source_and_paper(profile, c, s, policy):
    cfg = fp.configuration(profile)
    assert (cfg.synthesis.confusion, cfg.kd_weight, cfg.label_policy) == (c, s, policy)
    assert (cfg.epochs, cfg.inverse_epochs, cfg.batch_size) == (100, 100, 64)
    assert (cfg.learning_rate, cfg.kd_temperature, cfg.contrast_temperature) == (1e-4, 4, .5)
    assert cfg.synthesis.batches * cfg.synthesis.batch_size == 1024
    assert cfg.synthesis.steps == 400
    for invalid in (dict(label_policy="oracle"), dict(epochs=0), dict(kd_temperature=float("nan"))):
        with pytest.raises(ValueError):
            replace(cfg, **invalid)


@pytest.mark.cpu_integration
def test_purify_preserves_training_model_bn_and_random_streams():
    torch.manual_seed(17)
    student = build_model("small_cnn", dataset_name="cifar10", device="cpu").train()
    student.classifier.bias.requires_grad_(False)
    state = copy.deepcopy(student.state_dict())
    cfg = fp.configuration("code", "smoke")
    before = _capture_rng()
    with torch.no_grad():
        repaired, diag = fp.purify(student, config=cfg)
    _same_rng(before)
    assert student.training and not student.classifier.bias.requires_grad
    assert all(p.grad is None for p in student.parameters())
    assert not repaired.training and repaired is not student
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(student.parameters(), repaired.parameters()))
    assert all(torch.equal(t, state[k]) for k, t in student.state_dict().items())
    for name, m in repaired.named_modules():
        assert not m._forward_pre_hooks
        if isinstance(m, nn.BatchNorm2d):
            assert not m.training and not any(p.requires_grad for p in m.parameters())
            for k, t in m.state_dict().items():
                assert torch.equal(t, state[f"{name}.{k}"])
    json.dumps(diag, allow_nan=False)
    assert len(diag["training"]) == cfg.epochs
    again, details = fp.purify(student, config=cfg)
    assert all(torch.equal(t, again.state_dict()[k]) for k, t in repaired.state_dict().items())
    assert details["training"] == diag["training"]
    _same_rng(before)


@pytest.mark.fast
@pytest.mark.parametrize("bad", ["empty", "nonfinite", "range", "shape"])
def test_invalid_synthesis_raises_without_mutation_or_rng_drift(monkeypatch, bad):
    student = build_model("small_cnn", dataset_name="cifar10", device="cpu").train()
    state = copy.deepcopy(student.state_dict())

    def fake(ref, *, config, normalize, device):
        assert ref is not student and not ref.training
        assert all(not p.requires_grad for p in ref.parameters())
        raw = torch.rand(4, 3, 32, 32)
        torch.testing.assert_close(normalize(raw), 2 * raw - 1)
        random.random()
        np.random.random()
        if bad == "empty":
            raw = raw[:0]
        elif bad == "shape":
            raw = raw[:, :2]
        else:
            raw[0, 0, 0, 0] = math.nan if bad == "nonfinite" else 2
        return raw, {}

    monkeypatch.setattr(fp, "synthesize", fake)
    before = _capture_rng()
    with pytest.raises(ValueError):
        fp.purify(student, config=fp.configuration("code", "smoke"))
    _same_rng(before)
    assert student.training and all(torch.equal(t, state[k]) for k, t in student.state_dict().items())


@pytest.mark.fast
def test_known_and_scan_policies_preserve_failure_information():
    # A constant classifier can only support one class. It makes the fixed
    # policy's failure deterministic, without relying on a learned backdoor.
    class Constant(nn.Module):
        def forward(self, x):
            y = x.new_zeros(len(x), 10)
            y[:, 3] = 1
            return y

    raw = torch.full((4, 3, 4, 4), 0.5)
    cfg = replace(fp.configuration("code", "smoke"), inverse_epochs=1)
    unchanged, log = fp._repair_views(Constant(), raw, nn.Identity(), cfg)
    assert torch.equal(raw, unchanged)
    assert log["selected_label"] is None and log["status"] == "no_nonzero_solution"
    assert [c["class"] for c in log["candidates"]] == [0]
    _, scan = fp._repair_views(Constant(), raw, nn.Identity(), replace(cfg, label_policy="scan"))
    assert [c["class"] for c in scan["candidates"]] == list(range(10))
    assert scan["selected_label"] == 3 and scan["status"] == "accepted"


@pytest.mark.fast
def test_one_step_matches_analytic_contrast_and_distillation():
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(3, 4)
            self.fc = nn.Linear(4, 10)

        def forward(self, x):
            return self.fc(self.encoder(x))

    torch.manual_seed(8)
    student = Probe().double()
    reference = Probe().double().eval().requires_grad_(False)
    original = copy.deepcopy(reference.state_dict())
    clean, repair = torch.randn(2, 5, 3, dtype=torch.float64)
    cfg = replace(fp.configuration("appendix", "smoke"), learning_rate=.05,
                  weight_decay=0., momentum=0.)
    anchor = F.normalize(student.encoder(repair), dim=1)
    positive = F.normalize(reference.encoder(clean), dim=1)
    negative = F.normalize(reference.encoder(repair), dim=1)
    margin = (anchor * (negative - positive)).sum(1) / cfg.contrast_temperature
    ce = F.softplus(margin).mean()
    t = cfg.kd_temperature
    p = (reference(clean) / t).softmax(1)
    log_q = (student(clean) / t).log_softmax(1)
    kd = (p * (p.log() - log_q)).sum(1).mean() * t**2
    params = list(student.parameters())
    grad = torch.autograd.grad(ce + cfg.kd_weight * kd, params)
    expected = [w.detach() - cfg.learning_rate * g for w, g in zip(params, grad)]
    history = fp._align(student, reference, clean, repair, cfg)
    assert history[0]["alignment"] == pytest.approx(ce.item())
    assert history[0]["self_kd"] == pytest.approx(kd.item())
    for w, target in zip(student.parameters(), expected):
        torch.testing.assert_close(w, target)
    assert all(torch.equal(t, original[k]) for k, t in reference.state_dict().items())
    assert not reference.fc._forward_pre_hooks and not student.fc._forward_pre_hooks
