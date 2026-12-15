"""Data-free synthetic inputs for post-training purification of a CIFAR-10 student.

Independent implementation of FedPurify (Xue et al., KDD 2026, Eq. 5 and
Appendix C.1) and its CMI stage (Fang et al.). Reference implementation:
https://github.com/XueBaolu/FedPurify/tree/378d0f7cd4581675855e61318a1ae43e609f7e1c/CMI

The upstream visualization script targets Tiny ImageNet. We use 32x32 RGB,
the FD student's normalization, and the paper's 1024-image budget. Crops use
PyTorch in place of Kornia. PNG quantization is reproduced in memory.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass
import math
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SynthesisConfig:
    batches: int = 16
    batch_size: int = 64
    steps: int = 400
    lr: float = 2e-4
    bn: float = 1.0
    ce: float = 0.5
    contrastive: float = 0.8
    temperature: float = 0.1
    confusion: float = 0.005
    confusion_reduction: str = "sum"

    def __post_init__(self) -> None:
        for name in ("batches", "batch_size", "steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.batch_size < 2:
            raise ValueError("CMI requires at least two images per batch")
        for name in ("lr", "temperature", "bn", "ce", "contrastive", "confusion"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid synthesis parameter {name}")
        if self.lr == 0 or self.temperature == 0:
            raise ValueError("lr and temperature must be positive")
        if self.confusion_reduction not in {"sum", "mean"}:
            raise ValueError("confusion_reduction must be sum (Eq. 5) or mean (code)")

    @classmethod
    def smoke(cls) -> SynthesisConfig:
        return cls(batches=2, batch_size=8, steps=2)


def _generator() -> nn.Module:
    # A fresh generator and latent batch for each round of synthesis.
    blocks = [nn.Linear(256, 128 * 8 * 8), nn.Unflatten(1, (128, 8, 8)),
              nn.BatchNorm2d(128)]
    for channels in (128, 64):
        blocks.extend([
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.LeakyReLU(negative_slope=0.2),
        ])
    blocks.extend([nn.Conv2d(64, 3, 3, padding=1), nn.Sigmoid()])
    network = nn.Sequential(*blocks)
    for layer in network:
        if isinstance(layer, (nn.Linear, nn.Conv2d, nn.BatchNorm2d)):
            nn.init.normal_(layer.weight, float(isinstance(layer, nn.BatchNorm2d)), 0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return network


def _views(x: Tensor) -> tuple[Tensor, Tensor]:
    """Independent per-image padded crops, resized crops and horizontal flips."""
    n, _, h, w = x.shape
    device = x.device
    i = torch.arange(n, device=device)
    columns = torch.arange(w, device=device)[None, :]
    rows = torch.arange(h, device=device)[None, :]
    dx, dy = torch.randint(9, (2, n, 1), device=device)
    flip = torch.rand(n, 1, device=device) < 0.5
    xx = dx + torch.where(flip, w - 1 - columns, columns)
    yy = dy + rows
    padded = F.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
    full = padded[i[:, None, None], yy[:, :, None], xx[:, None, :]].permute(0, 3, 1, 2)

    # Select the first valid proposed box or fall back to the entire square.
    area = torch.empty(n, 10, device=device).uniform_(0.25, 1.0) * (h * w)
    bound = math.log(4.0 / 3.0)
    aspect = torch.empty_like(area).uniform_(-bound, bound).exp()
    widths = torch.sqrt(area * aspect).round()
    heights = torch.sqrt(area / aspect).round()
    valid = (widths <= w) & (heights <= h)
    first = valid.long().argmax(dim=1)
    cw = torch.where(valid.any(dim=1), widths[i, first], w)
    ch = torch.where(valid.any(dim=1), heights[i, first], h)
    x0 = (torch.rand(n, device=device) * (w - cw + 1)).floor()
    y0 = (torch.rand(n, device=device) * (h - ch + 1)).floor()
    flip = torch.rand(n, 1, device=device) < 0.5
    fx = torch.where(flip, w - 1 - columns, columns) / (w - 1)
    gx = (x0[:, None] + fx * (cw[:, None] - 1)) * (2 / (w - 1)) - 1
    gy = (y0[:, None] + rows / (h - 1) * (ch[:, None] - 1)) * (2 / (h - 1)) - 1
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), dim=-1)
    return full, F.grid_sample(x, grid, mode="bilinear", align_corners=True)


class _Moments:
    """Capture BN inputs before in-place activations. Match only the global view."""

    def __init__(self) -> None:
        self.match = True
        self.features: list[Tensor] = []
        self.penalties: list[Tensor] = []

    def observe(self, layer: nn.BatchNorm2d, args: tuple[Tensor, ...]) -> None:
        x = args[0]
        self.features.append(x.mean(dim=(2, 3)))
        if self.match:
            var, mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)
            self.penalties.append((mean - layer.running_mean).norm() +
                                  (var - layer.running_var).norm())

    def take(self) -> Tensor:
        features = torch.cat(self.features, dim=1)
        self.features.clear()
        return features


def _confusion(logits: Tensor, reduction: str) -> Tensor:
    log_p = F.log_softmax(logits, dim=1)
    norm2 = logits.square().sum(dim=1)
    if reduction == "mean":
        norm2 = norm2 / logits.size(1)
    return (norm2 + (log_p.exp() * log_p).sum(dim=1)).mean()


def _contrast(pair: Tensor, history: Tensor, head: nn.Module, temperature: float) -> Tensor:
    if history.size(0) > 4096:
        history = history[torch.randperm(len(history), device=history.device)[:4096]]
    both = torch.cat((pair, history))
    queries = F.normalize(head(both[:, 0]), dim=1)
    with torch.no_grad():
        keys = F.normalize(head(both[:, 1]), dim=1)
    targets = torch.arange(len(both), device=pair.device)
    losses = F.cross_entropy(queries @ keys.T / temperature, targets, reduction="none")
    current = losses[:len(pair)].mean()
    return current + losses[len(pair):].mean() if len(history) else current


@torch.enable_grad()
def synthesize(
    model: nn.Module, *, config: SynthesisConfig,
    normalize: Callable[[Tensor], Tensor], device: str | torch.device,
) -> tuple[Tensor, dict]:
    """Return CPU float images in [0,1] and JSON diagnostics. Caller controls RNG."""
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Synthesis needs a frozen model in eval mode")
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not layers or any(m.running_mean is None or m.running_var is None for m in layers):
        raise ValueError("CMI requires BatchNorm2d running statistics")
    width = sum(layer.num_features for layer in layers)
    head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 256)).to(device)
    head_opt = torch.optim.Adam(head.parameters(), lr=config.lr)
    memory = torch.empty((0, 2, width), device=device)
    batches, diagnostics = [], []
    moments = _Moments()
    n = config.batch_size
    with ExitStack() as stack:
        for layer in layers:
            stack.callback(layer.register_forward_pre_hook(moments.observe).remove)
        for batch_id in range(config.batches):
            gen = _generator().to(device)
            latent = nn.Parameter(torch.randn(n, 256, device=device))
            targets = torch.randint(10, (n,), device=device).sort().values
            opt = torch.optim.Adam([*gen.parameters(), latent], lr=config.lr, betas=(0.5, 0.999))
            best_loss = math.inf
            for step in range(config.steps):
                opt.zero_grad(set_to_none=True)
                head_opt.zero_grad(set_to_none=True)
                images = gen(latent)
                full, crop = _views(images)
                moments.match = True
                logits = model(normalize(full))
                if logits.shape != (n, 10):
                    raise ValueError("Expected a CIFAR-10 student with 10 logits")
                bn = torch.stack(moments.penalties).sum()
                moments.penalties.clear()
                full_features = moments.take().detach()
                moments.match = False
                model(normalize(crop))
                pair = torch.stack((moments.take(), full_features), dim=1)
                ce = F.cross_entropy(logits, targets)
                cr = _contrast(pair, memory, head, config.temperature)
                confusion = _confusion(logits, config.confusion_reduction)
                loss = config.bn * bn + config.ce * ce + config.contrastive * cr + config.confusion * confusion
                score = loss.detach().item()
                if not math.isfinite(score):
                    raise FloatingPointError(f"Nonfinite CMI objective at batch {batch_id}, step {step}")
                if score < best_loss:
                    best_loss = score
                    best_images, best_pair = images.detach(), pair.detach()
                    record = dict(batch=batch_id + 1, step=step + 1, loss=score, bn=bn.item(),
                                  ce=ce.item(), contrastive=cr.item(), confusion=confusion.item())
                loss.backward()
                opt.step()
                head_opt.step()
            # Upstream ImagePool truncates to uint8 and ToTensor restores [0,1].
            batches.append((best_images.cpu() * 255).to(torch.uint8).float().div_(255))
            memory = torch.cat((memory, best_pair))[-40960:]
            diagnostics.append(record)
    output = torch.cat(batches)
    return output, {"config": asdict(config), "n_images": len(output),
                    "bn_channels": width, "best_per_batch": diagnostics}
