"""Stateful ExpGuard + PredictionFilter (EG+F) for proxy-logit federated distillation.

Port target:
  ZIB-IOL/FedDistill: byzantine/defences.py::{PredictionFilter, ExpWeights}
  ZIB-IOL/FedDistill: utilities.py::{filter_outlier_scores, top_ev}

In the source EG+F is the exponential-weights wrapper around PredictionFilter.
PredictionFilter's *outlier scores* are used; its hard-filtered mean is
computed and discarded by ExpWeights. Consequently this module deliberately
DOES NOT hard-filter individual client predictions.

The destination transmits LOGITS, whereas the upstream defences work with
PROBABILITIES. We use softmax(logits / destination_distill_temperature) prior
to scoring and aggregation, preserving the destination's target semantics.

This module never touches labels, attacker identity, client model parameters,
student predictions, or VCAA/NIABD state.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch

EGF_ALGORITHM_VERSION = "egf-expguard-filter-pca-v1"


@torch.no_grad()
def prediction_filter_scores(
    client_probabilities: torch.Tensor,
    *,
    solver: str = "power",
    chunk_size: int = 128,
    power_iterations: int = 400,
) -> torch.Tensor:
    """Return average per-client absolute PCA projection, shape [n_clients].

    Input [n_clients, n_proxy, n_classes], each row a probability vector.
    For each proxy image, covariance is across clients and the projected
    centered prediction is measured along the leading class-space direction.

    power: follows upstream all-ones-initialized 400-step power iteration.
    eigh: numerically stable eigen-decomposition of the SAME covariance,
          useful for sensitivity analysis (not exact upstream arithmetic).
    """
    if client_probabilities.ndim != 3:
        raise ValueError("client probabilities must have shape [client, proxy, class]")
    n_clients, n_proxy, n_classes = map(int, client_probabilities.shape)
    if n_clients < 2 or n_proxy < 1 or n_classes < 2:
        raise ValueError("EG+F requires >=2 clients, >=1 proxy samples, >=2 classes")
    if solver not in ("power", "eigh"):
        raise ValueError("solver must be 'power' or 'eigh'")
    if int(chunk_size) < 1 or int(power_iterations) < 1:
        raise ValueError("chunk size and iterations must be positive")
    if not bool(torch.isfinite(client_probabilities).all()):
        raise ValueError("non-finite EG+F client probability")
    if bool((client_probabilities < 0).any()) or not bool(
        torch.allclose(client_probabilities.sum(dim=-1), torch.ones_like(client_probabilities.sum(dim=-1)), atol=1e-4, rtol=1e-4)
    ):
        raise ValueError("EG+F client predictions must be normalized probabilities")

    accum = torch.zeros(n_clients, dtype=torch.float64, device=client_probabilities.device)
    for lo in range(0, n_proxy, int(chunk_size)):
        hi = min(lo + int(chunk_size), n_proxy)
        # [proxy, clients, classes]
        pred = client_probabilities[:, lo:hi, :].permute(1, 0, 2).contiguous()
        centered = pred - pred.mean(dim=1, keepdim=True)
        cov = torch.bmm(centered.transpose(1, 2), centered) / (n_clients - 1)
        if solver == "power":
            # Mirrors the upstream top_ev: v = ones; 400 iterations; eps=1e-10.
            direction = torch.ones(
                (hi - lo, n_classes, 1),
                dtype=pred.dtype, device=pred.device,
            )
            for _ in range(int(power_iterations)):
                mv = torch.bmm(cov, direction)
                norm = torch.linalg.vector_norm(mv, ord=2, dim=1, keepdim=True)
                direction = mv / norm.clamp_min(1e-10)
            direction = direction.squeeze(-1)
        else:
            direction = torch.linalg.eigh(cov).eigenvectors[:, :, -1]
        deviations = torch.abs(torch.bmm(centered, direction.unsqueeze(-1)).squeeze(-1))
        if not bool(torch.isfinite(deviations).all()):
            raise ValueError("non-finite EG+F PCA projection")
        accum += deviations.double().sum(dim=0)
    scores = (accum / n_proxy).float()
    if not bool(torch.isfinite(scores).all()) or bool((scores < 0).any()):
        raise ValueError("non-finite / negative EG+F outlier score")
    return scores


class EGFAggregator:
    """An independent, checkpointable server-side EG+F controller.

    Teacher identities are immutable client IDs. Full participation is required
    in the selected synchronous Case Study 2; no missing-client implicit remap.
    ExpWeights update: log_w_i <- log_w_i - eta * score_i, every round.
    """

    def __init__(
        self,
        *,
        num_clients: int,
        exp_stepsize: float = 1.0,
        solver: str = "power",
        chunk_size: int = 128,
        power_iterations: int = 400,
    ):
        if int(num_clients) < 2:
            raise ValueError("EG+F requires at least two clients")
        if not math.isfinite(float(exp_stepsize)) or float(exp_stepsize) < 0:
            raise ValueError("EG+F exp_stepsize must be finite and nonnegative")
        if solver not in ("power", "eigh"):
            raise ValueError("EG+F solver must be 'power' or 'eigh'")
        if int(chunk_size) < 1 or int(power_iterations) < 1:
            raise ValueError("EG+F solver settings must be positive")
        self.num_clients = int(num_clients)
        self.exp_stepsize = float(exp_stepsize)
        self.solver = str(solver)
        self.chunk_size = int(chunk_size)
        self.power_iterations = int(power_iterations)
        self.round_count = 0
        self._log_weights = torch.zeros(self.num_clients, dtype=torch.float64)

    def state_dict(self) -> dict:
        return {
            "version": EGF_ALGORITHM_VERSION,
            "num_clients": self.num_clients,
            "exp_stepsize": self.exp_stepsize,
            "solver": self.solver,
            "chunk_size": self.chunk_size,
            "power_iterations": self.power_iterations,
            "round_count": self.round_count,
            "log_weights": self._log_weights.tolist(),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("version") != EGF_ALGORITHM_VERSION:
            raise ValueError("EG+F state version mismatch")
        for k in ("num_clients", "exp_stepsize", "solver", "chunk_size", "power_iterations"):
            if state.get(k) != getattr(self, k):
                raise ValueError(f"EG+F checkpoint configuration mismatch: {k}")
        weights = torch.as_tensor(state["log_weights"], dtype=torch.float64)
        if weights.shape != (self.num_clients,) or not bool(torch.isfinite(weights).all()):
            raise ValueError("Invalid EG+F checkpoint log_weights")
        if int(state["round_count"]) < 0:
            raise ValueError("Invalid EG+F checkpoint round count")
        self._log_weights = weights.clone()
        self.round_count = int(state["round_count"])

    @torch.no_grad()
    def aggregate(
        self,
        knowledge_by_client: Mapping[int, object],
        client_ids: Sequence[int],
        *,
        temperature: float,
    ) -> tuple[torch.Tensor, dict]:
        if not math.isfinite(float(temperature)) or float(temperature) <= 0:
            raise ValueError("EG+F temperature must be finite and positive")
        ids = [int(i) for i in client_ids]
        if ids != list(range(self.num_clients)):
            raise ValueError(
                "EG+F CS2 requires synchronized, ordered uploads from exactly "
                "all client IDs 0..N-1"
            )
        tensors = []
        for i in ids:
            if i not in knowledge_by_client:
                raise ValueError(f"Missing client {i} proxy predictions")
            logits = knowledge_by_client[i].logits
            if logits.ndim != 2 or logits.numel() == 0:
                raise ValueError("Invalid client logits shape")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError(f"Non-finite uploaded logits from client {i}")
            tensors.append(logits.detach().to(device="cpu", dtype=torch.float32))
        try:
            logit_stack = torch.stack(tensors, dim=0)
        except RuntimeError as ex:
            raise ValueError("EG+F requires proxy row/class alignment") from ex
        probs = torch.softmax(logit_stack / float(temperature), dim=-1)
        scores = prediction_filter_scores(
            probs,
            solver=self.solver,
            chunk_size=self.chunk_size,
            power_iterations=self.power_iterations,
        )
        # Invariant to arbitrary common scaling, unlike naive product of weights.
        self._log_weights -= self.exp_stepsize * scores.double().cpu()
        if not bool(torch.isfinite(self._log_weights).all()):
            raise ValueError("Non-finite EG+F cumulative weights")
        self._log_weights -= torch.logsumexp(self._log_weights, dim=0)
        weights = self._log_weights.exp()
        target = (probs.double() * weights[:, None, None]).sum(dim=0).float()
        target = target / target.sum(dim=1, keepdim=True)
        if not bool(torch.isfinite(target).all()):
            raise ValueError("Non-finite EG+F aggregated target")
        self.round_count += 1
        diagnostics = {
            "algorithm_version": EGF_ALGORITHM_VERSION,
            "round": self.round_count,
            "solver": self.solver,
            "exp_stepsize": self.exp_stepsize,
            "prediction_temperature": float(temperature),
            "n_proxy": int(probs.shape[1]),
            "effective_teacher_count": float((1.0 / weights.square().sum()).item()),
            "records": [
                {
                    "client_id": i,
                    "outlier_score": float(scores[i].item()),
                    "normalized_weight": float(weights[i].item()),
                }
                for i in ids
            ],
        }
        return target, diagnostics
