"""FedPurify adapted to a converged FD student, with no access to real data.

Algorithm references (independent PyTorch implementation):
  Xue et al., KDD 2026, DOI 10.1145/3770855.3817751
  XueBaolu/FedPurify @ 378d0f7cd4581675855e61318a1ae43e609f7e1c
  fed_purify.py (main, train_step), MCL/inversion_torch.py, and CMI/.
Only the student copy and scalar diagnostics leave this module.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import math
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dataset_metadata import dataset_normalization
from purify_synthesis import SynthesisConfig, synthesize


@dataclass(frozen=True)
class PurifyConfig:
    synthesis: SynthesisConfig
    label_policy: str = "fixed-0"
    inverse_epochs: int = 100
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-4
    momentum: float = 0.9
    weight_decay: float = 1e-4
    contrast_temperature: float = 0.5
    kd_temperature: float = 4.0
    kd_weight: float = 1.0
    synthesis_seed: int = 6
    defense_seed: int = 78

    def __post_init__(self) -> None:
        if self.label_policy not in ("fixed-0", "scan"):
            raise ValueError("Unknown label policy")
        if any(type(n) is not int or n < 1 for n in
               (self.inverse_epochs, self.epochs, self.batch_size)):
            raise ValueError("Positive integer counts required")
        for x in (self.learning_rate, self.kd_weight, self.contrast_temperature, self.kd_temperature):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("Expected positive finite learning rate, temperatures and KD weight")


def configuration(profile: str, scale: str = "formal") -> PurifyConfig:
    """Differentiate released-code, paper text and appendix settings."""
    settings = {"code": (0.0, 1.0, "fixed-0"), "appendix": (0.005, 0.1, "scan"),
                "paper": (0.05, 0.5, "scan")}
    confusion, weight, labels = settings[profile]
    synthesis = SynthesisConfig(confusion=confusion)
    result = PurifyConfig(synthesis=synthesis, label_policy=labels, kd_weight=weight)
    if scale == "formal":
        return result
    if scale == "pilot":
        return replace(result, synthesis=replace(synthesis, batches=2, steps=20),
                       inverse_epochs=10, epochs=5)
    if scale == "smoke":
        return replace(result, synthesis=replace(SynthesisConfig.smoke(), confusion=confusion),
                       inverse_epochs=2, epochs=1, batch_size=8)
    raise ValueError(scale)


def _shuffled(images, n):
    for idx in torch.randperm(len(images), device=images.device).split(n):
        yield images[idx]


def _finite(loss):
    if not torch.isfinite(loss).all().item():
        raise FloatingPointError("Nonfinite FedPurify objective or gradient")


def _repair_views(reference, x, normalize, cfg):
    """Estimate internal negative views from synthetic inputs only.

    Retain the author's two-branch regularizer and constrained selection. A
    failed inversion is explicitly recorded, never replaced by the true pattern.
    """
    accepted = []
    reports = []
    for label in ([0] if cfg.label_policy == "fixed-0" else range(10)):
        components = nn.Parameter(x.new_tensor(np.random.rand(2, *x.shape[1:])))
        opt = torch.optim.Adam([components], lr=0.1, betas=(0.5, 0.9))
        cost = 1e-3
        best_size = best_reg = math.inf
        streak = 0
        peak = 0.0
        best = None
        for epoch in range(cfg.inverse_epochs):
            stats = []
            for clean in _shuffled(x, cfg.batch_size):
                opt.zero_grad(set_to_none=True)
                clipped = components.clamp(0, 1)
                viewed = (clean + clipped[0] - clipped[1]).clamp(0, 1)
                output = reference(normalize(viewed))
                reg = (torch.tanh(components / 10) / (2 - 1e-7) + 0.5).max(dim=1).values.sum()
                y = torch.full((len(clean),), label, dtype=torch.long, device=x.device)
                loss = F.cross_entropy(output, y) + cost * reg
                _finite(loss)
                loss.backward()
                _finite(components.grad)
                opt.step()
                stats.append(torch.stack((output.detach().argmax(1).eq(y).float().mean(), reg.detach())))
            rate, penalty = torch.stack(stats).double().mean(0).tolist()
            peak = max(peak, rate)
            passed = rate >= 0.9
            with torch.no_grad():
                current = clipped.detach().masked_fill(clipped.detach() < 1 / 255, 0)
                offset = current[0] - current[1]
                size = int(offset.ne(0).any(0).sum().item())
                if passed and penalty < best_reg and size < best_size:
                    best_size, best_reg, best = size, penalty, offset.clone()
                    components.copy_(current)
            streak = max(streak, 0) + 1 if passed else min(streak, 0) - 1
            if abs(streak) == 10:
                cost *= 1.5 if passed else 1.5 ** -1.5
                streak = 0
        ok = best is not None and best_size > 0
        reports.append({"class": label, "peak_synthetic_rate": peak, "usable": ok,
                        "pixels": int(best_size) if best is not None else None})
        if ok:
            accepted.append((best.abs().sum().item(), label, best))
    # The published code keeps an all-zero residual on failure. Preserve that
    # behavior and the ensuing KD pass, while flagging this run in the tables.
    if accepted:
        _, chosen, residual = min(accepted, key=lambda item: (item[0], item[1]))
        status = "accepted"
    else:
        chosen, residual, status = None, torch.zeros_like(x[0]), "no_nonzero_solution"
    return (x + residual).clamp(0, 1).detach(), {
        "status": status, "selected_label": chosen, "candidates": reports,
    }


def _features(model, images):
    """Use the input to the classifier, i.e. the final pooled representation."""
    head = getattr(model, "fc", getattr(model, "classifier", None))
    if not isinstance(head, nn.Linear):
        raise ValueError("Expected the project ResNet18V2 or SmallCNN classifier")
    values = []
    hook = head.register_forward_pre_hook(lambda _, args: values.append(args[0]))
    try:
        logits = model(images)
    finally:
        hook.remove()
    if len(values) != 1 or values[0].ndim != 2:
        raise ValueError("Ambiguous final representation")
    return logits, values[0]


def _align(student, reference, clean, repair, cfg):
    student.train()
    for m in student.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval().requires_grad_(False)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg.learning_rate, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    # The reference never changes, so compute its targets only once.
    def cache(images):
        outputs = [_features(reference, batch) for batch in images.split(cfg.batch_size)]
        return tuple(torch.cat(values, dim=0) for values in zip(*outputs))
    t = cfg.kd_temperature
    with torch.no_grad():
        logits, pos = cache(clean)
        _, neg = cache(repair)
        kd_targets = (logits / t).softmax(dim=1)
    history = []
    for epoch in range(cfg.epochs):
        losses = []
        for idx in torch.randperm(len(clean), device=clean.device).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            _, z = _features(student, repair[idx])
            pair = torch.stack([F.cosine_similarity(z, h[idx], dim=-1, eps=1e-8)
                                for h in (pos, neg)], dim=1)
            contrast = F.cross_entropy(pair / cfg.contrast_temperature, torch.zeros_like(idx))
            log_p = F.log_softmax(student(clean[idx]) / t, dim=1)
            preserve = F.kl_div(log_p, kd_targets[idx], reduction="batchmean") * t**2
            loss = contrast + cfg.kd_weight * preserve
            _finite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float("inf"), error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack((contrast.detach(), preserve.detach())))
        c, k = torch.stack(losses).mean(dim=0).tolist()
        history.append({"epoch": epoch+1, "alignment": c, "self_kd": k})
    student.eval()
    for p in student.parameters():
        _finite(p)
    return history


@torch.enable_grad()
def purify(student: nn.Module, *, config: PurifyConfig) -> tuple[nn.Module, dict]:
    """Return a repaired copy. No train/test loaders, attack files or oracle pixels."""
    device = next(student.parameters()).device
    gpu = device.type == "cuda"
    start = time.perf_counter()
    if gpu:
        torch.cuda.synchronize(device)
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[device.index] if gpu else []):
            def seed_stage(seed):
                torch.random.default_generator.manual_seed(seed)
                if gpu:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)

            seed_stage(config.synthesis_seed)
            reference = copy.deepcopy(student).eval().requires_grad_(False)
            spec = dataset_normalization("cifar10")
            mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1)
                         for v in (spec.mean, spec.std))

            def normalize(raw):
                return (raw - mean) / std

            raw, synthesis = synthesize(reference, config=config.synthesis,
                                        normalize=normalize, device=device)
            if raw.ndim != 4 or tuple(raw.shape[1:]) != (3, 32, 32) or len(raw) == 0:
                raise ValueError("Invalid CIFAR-10 synthesis batch")
            if not torch.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
                raise ValueError("Synthesis must return finite images in [0,1]")
            raw = raw.to(device)
            seed_stage(config.defense_seed)
            repaired_views, inversion = _repair_views(reference, raw, normalize, config)
            repaired = copy.deepcopy(student).requires_grad_(True)
            history = _align(repaired, reference, normalize(raw), normalize(repaired_views), config)
            if gpu:
                torch.cuda.synchronize(device)
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)
    diagnostics = {"configuration": asdict(config), "synthesis": synthesis,
                   "inversion": inversion, "training": history,
                   "postprocess_seconds": time.perf_counter() - start}
    return repaired, diagnostics
