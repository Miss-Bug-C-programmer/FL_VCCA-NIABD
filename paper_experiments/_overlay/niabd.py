from __future__ import annotations
from paper_experiments.variants import niabd_mode as _paper_niabd_mode, update_unprotected_memory as _paper_update_unprotected_memory

from dataclasses import dataclass
from math import ceil, log
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from admission import TeacherKnowledge
from defense import DefenseResult, TeacherDefenseRecord
from numeric_integrity import require_finite_tensor


NIABD_ALGORITHM_VERSION = "niabd-v14-coordinate-corroborated-recovery"
RESULT_SCHEMA_VERSION = "fedagg-results-v3"
_ROBUST_MAD_SCALE = 1.4826


@dataclass(frozen=True)
class NIABDConfig:
    """Prediction-only NIABD configuration.

    The legacy prototype/threshold names remain available for old experiment
    files.  Trusted memory is updated from a robust current center after
    clipping to the previous trusted state.  The controller phase is derived
    only from server-observable teacher statistics.
    """

    initial_threshold: float = 2.0
    minimum_threshold: float = 0.5
    maximum_threshold: float = 6.0
    transition_smoothness: float = 1.0
    prototype_learning_rate: float = 0.01
    threshold_learning_rate: float = 0.01
    potentiation_balance: float = 0.5
    threshold_decay: float = 0.01
    benign_deviation_limit: float = 4.0
    warmup_rounds: int = 1
    minimum_standard_deviation: float = 0.1
    reference_source: str = "prototype"
    epsilon: float = 1e-6
    memory_quantile: float = 0.95
    maximum_memory_anomaly_fraction: float = 0.10
    teacher_score_beta: float = 3.0
    teacher_score_scale_floor: float = 1e-3
    teacher_score_effective_floor: float = 0.05
    teacher_score_z_cap: float = 12.0
    consensus_purification_threshold: float = 1.5
    minimum_consensus_teachers: int = 4
    consensus_recovery_fraction: float = 0.75
    threshold_exposure_quantile: float = 0.75
    proxy_chunk_size: int = 0
    risk_ema_beta: float = 0.30
    risk_on: float = 1.25
    risk_off: float = 0.60
    onset_patience: int = 2
    recovery_patience: int = 2
    stable_patience: int = 2
    memory_clip_z: float = 3.0
    reference_clip_z: float = 2.0
    normal_memory_lr: Optional[float] = None
    suspicious_memory_lr: float = 0.0
    recovery_memory_lr: float = 0.02
    clean_ce_weight_normal: float = 0.05
    clean_ce_weight_suspicious: float = 0.10
    clean_ce_weight_recovery: float = 0.20
    threshold_upward_step_limit: float = 0.05

    def __post_init__(self) -> None:
        if float(self.initial_threshold) <= 0.0:
            raise ValueError("initial_threshold must be positive.")
        if float(self.minimum_threshold) <= 0.0:
            raise ValueError("minimum_threshold must be positive.")
        if float(self.maximum_threshold) < float(self.minimum_threshold):
            raise ValueError("maximum_threshold must not be below minimum_threshold.")
        if not self.minimum_threshold <= self.initial_threshold <= self.maximum_threshold:
            raise ValueError("initial_threshold must lie within threshold bounds.")
        if float(self.transition_smoothness) <= 0.0:
            raise ValueError("transition_smoothness must be positive.")
        for name, value in (
            ("prototype_learning_rate", self.prototype_learning_rate),
            ("threshold_learning_rate", self.threshold_learning_rate),
            ("recovery_memory_lr", self.recovery_memory_lr),
        ):
            if not 0.0 < float(value) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1].")
        if not 0.0 <= float(self.suspicious_memory_lr) <= 1.0:
            raise ValueError("suspicious_memory_lr must be in [0, 1].")
        if self.normal_memory_lr is not None and not 0.0 < float(self.normal_memory_lr) <= 1.0:
            raise ValueError("normal_memory_lr must be in (0, 1].")
        if not 0.0 < float(self.potentiation_balance) < 1.0:
            raise ValueError("potentiation_balance must be in (0, 1).")
        if float(self.threshold_decay) <= 0.0:
            raise ValueError("threshold_decay must be positive.")
        if float(self.benign_deviation_limit) <= 0.0:
            raise ValueError("benign_deviation_limit must be positive.")
        if int(self.warmup_rounds) < 1:
            raise ValueError("warmup_rounds must be at least 1.")
        if float(self.minimum_standard_deviation) <= 0.0:
            raise ValueError("minimum_standard_deviation must be positive.")
        if self.reference_source not in {"prototype", "student"}:
            raise ValueError("reference_source must be 'prototype' or 'student'.")
        if float(self.epsilon) <= 0.0:
            raise ValueError("epsilon must be positive.")
        if not 0.0 < float(self.memory_quantile) < 1.0:
            raise ValueError("memory_quantile must be in (0, 1).")
        if not 0.0 <= float(self.maximum_memory_anomaly_fraction) <= 1.0:
            raise ValueError("maximum_memory_anomaly_fraction must be in [0, 1].")
        if float(self.teacher_score_beta) <= 0.0 or float(self.teacher_score_scale_floor) <= 0.0:
            raise ValueError("teacher score controls must be positive.")
        if float(self.teacher_score_effective_floor) <= 0.0:
            raise ValueError("teacher_score_effective_floor must be positive.")
        if float(self.teacher_score_z_cap) <= 0.0:
            raise ValueError("teacher_score_z_cap must be positive.")
        if float(self.consensus_purification_threshold) < 0.0:
            raise ValueError("consensus_purification_threshold must be non-negative.")
        if int(self.minimum_consensus_teachers) < 2:
            raise ValueError("minimum_consensus_teachers must be at least 2.")
        if not 0.5 < float(self.consensus_recovery_fraction) <= 1.0:
            raise ValueError("consensus_recovery_fraction must be in (0.5, 1].")
        if int(self.proxy_chunk_size) < 0:
            raise ValueError("proxy_chunk_size must be non-negative.")
        if not 0.0 < float(self.threshold_exposure_quantile) < 1.0:
            raise ValueError("threshold_exposure_quantile must be in (0, 1).")
        if not 0.0 < float(self.risk_ema_beta) <= 1.0:
            raise ValueError("risk_ema_beta must be in (0, 1].")
        if not 0.0 < float(self.risk_off) < float(self.risk_on):
            raise ValueError("risk_off must be below risk_on and positive.")
        for name, value in (
            ("onset_patience", self.onset_patience),
            ("recovery_patience", self.recovery_patience),
            ("stable_patience", self.stable_patience),
        ):
            if int(value) < 1:
                raise ValueError(f"{name} must be positive.")
        if float(self.memory_clip_z) <= 0.0 or float(self.reference_clip_z) <= 0.0:
            raise ValueError("memory/reference clip z values must be positive.")
        for value in (
            self.clean_ce_weight_normal,
            self.clean_ce_weight_suspicious,
            self.clean_ce_weight_recovery,
        ):
            if float(value) < 0.0:
                raise ValueError("clean CE weights must be non-negative.")
        if float(self.threshold_upward_step_limit) < 0.0:
            raise ValueError("threshold_upward_step_limit must be non-negative.")

    @property
    def effective_normal_memory_lr(self) -> float:
        return float(
            self.prototype_learning_rate
            if self.normal_memory_lr is None
            else self.normal_memory_lr
        )


class NeuroInspiredAdaptiveBackdoorDefense:
    """NIABD with trusted memory and a non-oracle NORMAL/SUSPICIOUS/RECOVERY controller."""

    name = "niabd"
    algorithm_version = NIABD_ALGORITHM_VERSION
    result_schema_version = RESULT_SCHEMA_VERSION
    NORMAL = "NORMAL"
    SUSPICIOUS = "SUSPICIOUS"
    RECOVERY = "RECOVERY"

    def __init__(self, config: Optional[NIABDConfig] = None) -> None:
        self.config = config or NIABDConfig()
        self._trusted_mean: Optional[torch.Tensor] = None
        self._trusted_variance: Optional[torch.Tensor] = None
        self._prototype_mean: Optional[torch.Tensor] = None
        self._prototype_variance: Optional[torch.Tensor] = None
        self._thresholds: Optional[torch.Tensor] = None
        self._phase = self.NORMAL
        self._risk_ema = 0.0
        self._round_risk = 0.0
        self._minority_risk = 0.0
        self._recovery_risk = 0.0
        self._recovery_risk_ema = 0.0
        self._consensus_shift = 0.0
        self._eligible_ratio = 0.0
        self._suspicious_rounds = 0
        self._recovery_rounds = 0
        self._stable_rounds = 0
        self._observation_count = 0
        self._eligible_teacher_observations = 0
        self._memory_update_rounds = 0
        self._consecutive_frozen_rounds = 0
        self._proxy_shape: Optional[Tuple[int, int]] = None
        self._proxy_version = ""

    def _set_memory(self, mean: torch.Tensor, variance: torch.Tensor) -> None:
        self._trusted_mean = mean.clone()
        self._trusted_variance = variance.clone()
        # Keep the old names as live aliases for existing callers.
        self._prototype_mean = self._trusted_mean
        self._prototype_variance = self._trusted_variance

    def reset(self) -> None:
        self._trusted_mean = None
        self._trusted_variance = None
        self._prototype_mean = None
        self._prototype_variance = None
        self._thresholds = None
        self._phase = self.NORMAL
        self._risk_ema = 0.0
        self._round_risk = 0.0
        self._minority_risk = 0.0
        self._recovery_risk = 0.0
        self._recovery_risk_ema = 0.0
        self._consensus_shift = 0.0
        self._eligible_ratio = 0.0
        self._suspicious_rounds = 0
        self._recovery_rounds = 0
        self._stable_rounds = 0
        self._observation_count = 0
        self._eligible_teacher_observations = 0
        self._memory_update_rounds = 0
        self._consecutive_frozen_rounds = 0
        self._proxy_shape = None
        self._proxy_version = ""

    def snapshot_state(self) -> dict:
        return {
            "trusted_mean": None if self._trusted_mean is None else self._trusted_mean.clone(),
            "trusted_variance": None if self._trusted_variance is None else self._trusted_variance.clone(),
            "prototype_mean": None if self._trusted_mean is None else self._trusted_mean.clone(),
            "prototype_variance": None if self._trusted_variance is None else self._trusted_variance.clone(),
            "thresholds": None if self._thresholds is None else self._thresholds.clone(),
            "phase": self._phase,
            "risk_ema": float(self._risk_ema),
            "round_risk": float(self._round_risk),
            "minority_risk": float(self._minority_risk),
            "recovery_risk": float(self._recovery_risk),
            "recovery_risk_ema": float(self._recovery_risk_ema),
            "consensus_shift": float(self._consensus_shift),
            "eligible_ratio": float(self._eligible_ratio),
            "suspicious_rounds": int(self._suspicious_rounds),
            "recovery_rounds": int(self._recovery_rounds),
            "stable_rounds": int(self._stable_rounds),
            "observation_count": int(self._observation_count),
            "eligible_teacher_observations": int(self._eligible_teacher_observations),
            "memory_update_rounds": int(self._memory_update_rounds),
            "consecutive_frozen_rounds": int(self._consecutive_frozen_rounds),
            "proxy_shape": self._proxy_shape,
            "proxy_version": self._proxy_version,
            "algorithm_version": self.algorithm_version,
        }

    def restore_state(self, state: dict) -> None:
        if str(state.get("algorithm_version")) != self.algorithm_version:
            raise ValueError("NIABD snapshot algorithm version mismatch.")
        trusted_mean = state.get("trusted_mean", state.get("prototype_mean"))
        trusted_variance = state.get("trusted_variance", state.get("prototype_variance"))
        self._trusted_mean = None if trusted_mean is None else trusted_mean.clone()
        self._trusted_variance = None if trusted_variance is None else trusted_variance.clone()
        self._prototype_mean = self._trusted_mean
        self._prototype_variance = self._trusted_variance
        thresholds = state.get("thresholds")
        self._thresholds = None if thresholds is None else thresholds.clone()
        phase = str(state.get("phase", self.NORMAL))
        if phase not in {self.NORMAL, self.SUSPICIOUS, self.RECOVERY}:
            raise ValueError("NIABD snapshot phase is invalid.")
        self._phase = phase
        self._risk_ema = float(state.get("risk_ema", 0.0))
        self._round_risk = float(state.get("round_risk", self._risk_ema))
        self._minority_risk = float(state.get("minority_risk", 0.0))
        self._recovery_risk = float(state.get("recovery_risk", 0.0))
        self._recovery_risk_ema = float(
            state.get("recovery_risk_ema", self._recovery_risk)
        )
        self._consensus_shift = float(state.get("consensus_shift", 0.0))
        self._eligible_ratio = float(state.get("eligible_ratio", 0.0))
        self._suspicious_rounds = int(state.get("suspicious_rounds", 0))
        self._recovery_rounds = int(state.get("recovery_rounds", 0))
        self._stable_rounds = int(state.get("stable_rounds", 0))
        self._observation_count = int(state.get("observation_count", 0))
        self._eligible_teacher_observations = int(state.get("eligible_teacher_observations", 0))
        self._memory_update_rounds = int(state.get("memory_update_rounds", 0))
        self._consecutive_frozen_rounds = int(state.get("consecutive_frozen_rounds", 0))
        shape = state.get("proxy_shape")
        self._proxy_shape = None if shape is None else tuple(int(value) for value in shape)
        self._proxy_version = str(state.get("proxy_version", ""))

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def risk_ema(self) -> float:
        return float(self._risk_ema)

    @property
    def prototype_mean(self) -> Optional[torch.Tensor]:
        return None if self._trusted_mean is None else self._trusted_mean.clone()

    @property
    def trusted_mean(self) -> Optional[torch.Tensor]:
        return self.prototype_mean

    @property
    def prototype_variance(self) -> Optional[torch.Tensor]:
        return None if self._trusted_variance is None else self._trusted_variance.clone()

    @property
    def trusted_variance(self) -> Optional[torch.Tensor]:
        return self.prototype_variance

    @property
    def thresholds(self) -> Optional[torch.Tensor]:
        return None if self._thresholds is None else self._thresholds.clone()

    @property
    def observation_count(self) -> int:
        return int(self._observation_count)

    def clean_ce_weight(self) -> float:
        return float(
            {
                self.NORMAL: self.config.clean_ce_weight_normal,
                self.SUSPICIOUS: self.config.clean_ce_weight_suspicious,
                self.RECOVERY: self.config.clean_ce_weight_recovery,
            }[self._phase]
        )

    @staticmethod
    def _to_cpu_float(logits: torch.Tensor, *, name: str) -> torch.Tensor:
        if not torch.is_tensor(logits) or logits.ndim != 2:
            raise ValueError(f"NIABD {name} must have shape [samples, classes].")
        if not torch.is_floating_point(logits):
            raise TypeError(f"NIABD {name} must use a floating dtype.")
        require_finite_tensor(logits, phase="niabd", metric=name)
        result = logits.detach().to(device="cpu", dtype=torch.float32)
        require_finite_tensor(result, phase="niabd", metric=f"{name}_float32")
        return result

    def _stack_knowledge(
        self,
        teacher_knowledge: Sequence[TeacherKnowledge],
    ) -> Tuple[torch.Tensor, Tuple[torch.dtype, ...], torch.Tensor]:
        if not teacher_knowledge:
            raise ValueError("NIABD requires at least one teacher.")
        tensors = [
            self._to_cpu_float(item.logits, name=f"teacher_logits[{index}]")
            for index, item in enumerate(teacher_knowledge)
        ]
        shape = tensors[0].shape
        if int(shape[0]) <= 0 or int(shape[1]) <= 1:
            raise ValueError("NIABD requires a non-empty [P,C] proxy with C > 1.")
        if any(tensor.shape != shape for tensor in tensors):
            raise ValueError("NIABD teacher logits must share one proxy shape.")
        versions = {str(item.metadata.proxy_version) for item in teacher_knowledge if str(item.metadata.proxy_version)}
        if len(versions) > 1:
            raise ValueError("NIABD teacher packets have mixed proxy versions.")
        incoming = next(iter(versions), "")
        if self._proxy_version and incoming != self._proxy_version:
            raise RuntimeError("NIABD proxy_version changed; call reset().")
        if incoming:
            self._proxy_version = incoming
        raw = torch.stack(tensors, dim=0)
        # Softmax probabilities are invariant to a per-query common logit
        # offset.  NIABD must therefore score, remember, and purify a canonical
        # representative of that equivalence class.  The offsets are restored
        # on output so the transport interface and benign in-threshold packets
        # keep their original numeric gauge.
        row_offsets = raw.mean(dim=-1, keepdim=True)
        centered = raw - row_offsets
        require_finite_tensor(centered, phase="niabd", metric="centered_teacher_logits")
        return (
            centered,
            tuple(item.logits.dtype for item in teacher_knowledge),
            row_offsets,
        )

    def _validate_memory_shape(self, shape: torch.Size) -> None:
        if self._trusted_mean is None:
            return
        expected = tuple(int(value) for value in shape)
        if tuple(self._trusted_mean.shape) != expected or tuple(self._trusted_variance.shape) != expected:
            raise RuntimeError("NIABD memory shape changed; call reset().")
        if self._proxy_shape is not None and tuple(self._proxy_shape) != expected:
            raise RuntimeError("NIABD proxy shape changed; call reset().")
        if tuple(self._thresholds.shape) != (expected[1],):
            raise RuntimeError("NIABD threshold shape is inconsistent with memory.")

    def _robust_center_variance(self, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        center = torch.median(values, dim=0).values
        mad = torch.median((values - center.unsqueeze(0)).abs(), dim=0).values
        scale = torch.maximum(
            mad * _ROBUST_MAD_SCALE,
            torch.full_like(mad, float(self.config.minimum_standard_deviation)),
        )
        variance = scale.square()
        require_finite_tensor(center, phase="niabd", metric="robust_center")
        require_finite_tensor(variance, phase="niabd", metric="robust_variance")
        return center, variance

    def _initialize_memory(self, values: torch.Tensor) -> None:
        center, variance = self._robust_center_variance(values)
        self._set_memory(center, variance)
        self._thresholds = torch.full(
            (int(values.shape[-1]),),
            float(self.config.initial_threshold),
            dtype=torch.float32,
        )
        self._observation_count = int(values.shape[0] * values.shape[1])
        self._eligible_teacher_observations = self._observation_count
        self._memory_update_rounds = 1
        self._proxy_shape = (int(values.shape[1]), int(values.shape[2]))

    def _upper_robust_z(
        self,
        values: torch.Tensor,
        floor: float,
    ) -> torch.Tensor:
        center = torch.median(values)
        mad = torch.median((values - center).abs())
        configured_floor = max(
            float(floor),
            float(self.config.teacher_score_effective_floor),
        )
        # Teacher-level metrics can be almost identical after VCAA narrows the
        # action cohort.  A tiny absolute MAD floor (1e-3) turns harmless
        # numerical differences into scores in the thousands.  Use a relative
        # dimensionless floor and an explicit finite cap.
        relative_floor = configured_floor * max(1.0, abs(float(center.item())))
        scale = max(float(_ROBUST_MAD_SCALE * mad.item()), relative_floor)
        z = torch.relu((values - center) / scale)
        return z.clamp_max(float(self.config.teacher_score_z_cap))

    def _teacher_metrics(
        self,
        abs_deviation: torch.Tensor,
        consensus_deviation: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        assert self._thresholds is not None
        threshold_view = self._thresholds.view(1, 1, -1)
        anomaly_fraction = (abs_deviation > threshold_view).float().mean(dim=(1, 2))
        high_quantile = torch.quantile(
            abs_deviation.reshape(abs_deviation.shape[0], -1),
            float(self.config.memory_quantile),
            dim=1,
        )
        mean_excess = torch.relu(abs_deviation - threshold_view).mean(dim=(1, 2))
        # Preserve proxy and class locality before reducing to one teacher
        # score.  Flattening P*C lets a coherent shift in one class or a small
        # subset of proxy queries disappear among thousands of normal cells.
        sample_tail = torch.quantile(
            abs_deviation.amax(dim=2),
            float(self.config.memory_quantile),
            dim=1,
        )
        class_tail = torch.quantile(
            abs_deviation,
            float(self.config.memory_quantile),
            dim=1,
        ).amax(dim=1)
        localized_tail = torch.maximum(sample_tail, class_tail)
        consensus_quantile = torch.quantile(
            consensus_deviation.reshape(consensus_deviation.shape[0], -1),
            float(self.config.memory_quantile),
            dim=1,
        )
        score = torch.stack(
            [
                self._upper_robust_z(anomaly_fraction, self.config.teacher_score_scale_floor),
                self._upper_robust_z(high_quantile, self.config.teacher_score_scale_floor),
                self._upper_robust_z(mean_excess, self.config.teacher_score_scale_floor),
                self._upper_robust_z(consensus_quantile, self.config.teacher_score_scale_floor),
                self._upper_robust_z(localized_tail, self.config.teacher_score_scale_floor),
            ],
            dim=0,
        ).amax(dim=0)
        eligible = (
            (score <= float(self.config.teacher_score_beta))
            & (high_quantile <= float(self.config.benign_deviation_limit))
            & (anomaly_fraction <= float(self.config.maximum_memory_anomaly_fraction))
            & (consensus_quantile <= float(self.config.benign_deviation_limit))
            & (localized_tail <= float(self.config.benign_deviation_limit))
        )
        return {
            "anomaly_fraction": anomaly_fraction,
            "high_quantile_deviation": high_quantile,
            "mean_excess": mean_excess,
            "consensus_deviation": consensus_quantile,
            "localized_tail_deviation": localized_tail,
            "teacher_memory_score": score,
            "eligible": eligible,
        }

    def _required_consensus_teachers(self, count: int) -> int:
        """Return the strict-majority quorum for an available teacher cohort.

        ``minimum_consensus_teachers`` remains the minimum *available* cohort
        size.  Requiring that same number to be memory-eligible made a four
        teacher cohort an unintended unanimity gate: one bounded non-IID
        minority response permanently disabled NIABD.  Once the configured
        cohort is available, the recovery fraction defines the safe compact
        majority and is never allowed to fall below two teachers.
        """

        return max(
            2,
            int(
                ceil(
                    float(self.config.consensus_recovery_fraction)
                    * int(count)
                )
            ),
        )

    def _bounded_bootstrap_minority(
        self,
        stacked: torch.Tensor,
        candidate_mask: torch.Tensor,
        center: torch.Tensor,
        student: Optional[torch.Tensor],
    ) -> bool:
        """Authorize a small-cohort majority only for bounded disagreement.

        The test is based solely on proxy responses and the immutable student
        reference.  The majority's own class-response magnitude supplies the
        scale, so the gate is invariant to a common logit offset and does not
        contain dataset, seed, client-identity, attack, or evaluation signals.
        An unbounded minority remains fail-closed; a bounded non-IID minority
        is excluded from the memory update rather than averaged into it.
        """

        minority = ~candidate_mask
        if not bool(minority.any().item()):
            return True
        if student is None or student.shape != center.shape:
            return False

        information_scale = torch.quantile(
            center.abs().reshape(-1),
            float(self.config.memory_quantile),
        ).clamp_min(float(self.config.minimum_standard_deviation))
        allowed = (
            float(self.config.benign_deviation_limit) * information_scale
        )
        minority_distance = torch.quantile(
            (stacked[minority] - center.unsqueeze(0)).abs().reshape(
                int(minority.sum().item()), -1
            ),
            float(self.config.memory_quantile),
            dim=1,
        ).amax()
        student_distance = torch.quantile(
            (student - center).abs().reshape(-1),
            float(self.config.memory_quantile),
        )
        return bool(
            (minority_distance <= allowed).item()
            and (student_distance <= allowed).item()
        )

    def _student_anchored_candidates(
        self,
        stacked: torch.Tensor,
        student: Optional[torch.Tensor],
        required: int,
        *,
        enforce_absolute_distance: bool = True,
    ) -> torch.Tensor:
        """Find an informative student-corroborated compact majority.

        Independent non-IID teachers can have no compact all-teacher MAD cluster
        before trusted memory exists.  After the student has learned from a real
        aggregation step, its proxy response provides an independent anchor for
        selecting the closest strict majority.  A near-uniform student is not
        allowed to authorize bootstrap, and the caller still applies the
        bounded-minority gate before any memory update.
        """

        count = int(stacked.shape[0])
        empty = torch.zeros(count, dtype=torch.bool)
        if student is None or student.shape != stacked.shape[1:]:
            return empty

        student_log_probabilities = torch.log_softmax(student, dim=-1)
        student_probabilities = student_log_probabilities.exp()
        student_information = (
            1.0
            + (
                student_probabilities * student_log_probabilities
            ).sum(dim=-1)
            / log(float(student.shape[-1]))
        ).mean()
        if float(student_information.item()) < float(
            self.config.teacher_score_effective_floor
        ):
            return empty

        teacher_probabilities = torch.softmax(stacked, dim=-1)
        distance = (
            teacher_probabilities
            - student_probabilities.unsqueeze(0)
        ).square().mean(dim=(1, 2))
        ranked = torch.argsort(distance)
        boundary = distance[ranked[int(required) - 1]]
        if (
            enforce_absolute_distance
            and float(boundary.item())
            > float(self.config.teacher_score_effective_floor)
        ):
            return empty
        return (distance < boundary) | torch.isclose(
            distance,
            boundary,
            rtol=1e-5,
            atol=1e-8,
        )

    def _warmup_candidates(
        self,
        stacked: torch.Tensor,
        *,
        student: Optional[torch.Tensor] = None,
        trim_for_recovery: bool = False,
    ) -> Tuple[torch.Tensor, str]:
        count = int(stacked.shape[0])
        required = self._required_consensus_teachers(count)
        if count < int(self.config.minimum_consensus_teachers):
            return torch.zeros(count, dtype=torch.bool), "freeze_insufficient_teachers"
        center, variance = self._robust_center_variance(stacked)
        z = (stacked - center.unsqueeze(0)).abs() / (torch.sqrt(variance).unsqueeze(0) + self.config.epsilon)
        distance = torch.quantile(z.reshape(count, -1), float(self.config.memory_quantile), dim=1)
        mask = distance <= float(self.config.benign_deviation_limit)
        if int(mask.sum().item()) < required:
            anchored = self._student_anchored_candidates(
                stacked,
                student,
                required,
            )
            if int(anchored.sum().item()) < required:
                return mask, "freeze_no_safe_candidate"
            anchored_center, _ = self._robust_center_variance(
                stacked[anchored]
            )
            if not self._bounded_bootstrap_minority(
                stacked,
                anchored,
                anchored_center,
                student,
            ):
                return mask, "freeze_no_safe_candidate"
            mask = anchored
        if (
            int(mask.sum().item())
            < int(self.config.minimum_consensus_teachers)
            and not self._bounded_bootstrap_minority(
                stacked,
                mask,
                center,
                student,
            )
        ):
            return mask, "freeze_no_safe_candidate"
        if trim_for_recovery and int(mask.sum().item()) > required:
            # A historical-memory fallback must not silently promote every
            # current teacher into trusted memory. Retain the most coherent
            # configured majority; boundary ties retain all equally supported
            # teachers rather than selecting by client ID.
            ranked = torch.argsort(
                torch.where(mask, distance, torch.full_like(distance, float("inf")))
            )
            boundary = distance[ranked[required - 1]]
            mask = mask & (
                (distance < boundary)
                | torch.isclose(distance, boundary, rtol=1e-5, atol=1e-6)
            )
        return mask, "warmup_robust_update"

    def _transition(
        self, risk: float, recovery_risk: float, *, student_supports_drift: bool = False
    ) -> None:
        beta = float(self.config.risk_ema_beta)
        self._risk_ema = beta * float(risk) + (1.0 - beta) * self._risk_ema
        self._recovery_risk_ema = (
            beta * float(recovery_risk)
            + (1.0 - beta) * self._recovery_risk_ema
        )
        if self._phase == self.NORMAL:
            self._recovery_rounds = 0
            self._stable_rounds = 0
            if self._risk_ema >= float(self.config.risk_on):
                self._suspicious_rounds += 1
            else:
                self._suspicious_rounds = 0
            if self._suspicious_rounds >= int(self.config.onset_patience):
                # A compact current cohort corroborated by the independent
                # student is collective drift, rather than evidence of an
                # outlier faction. Recovery keeps memory updates clipped.
                self._phase = (
                    self.RECOVERY
                    if self._recovery_risk_ema <= float(self.config.risk_off)
                    and student_supports_drift
                    else self.SUSPICIOUS
                )
                self._suspicious_rounds = 0
        elif self._phase == self.SUSPICIOUS:
            self._stable_rounds = 0
            # Exiting SUSPICIOUS must not require a frozen historical memory to
            # already match a legitimately drifting model.  Recovery is driven
            # by present-cohort agreement; the historical memory remains frozen
            # until RECOVERY, where it can move conservatively toward consensus.
            if self._recovery_risk_ema <= float(self.config.risk_off):
                self._recovery_rounds += 1
            else:
                self._recovery_rounds = 0
            if self._recovery_rounds >= int(self.config.recovery_patience):
                self._phase = self.RECOVERY
                self._recovery_rounds = 0
                self._stable_rounds = 0
        else:
            if (
                self._risk_ema >= float(self.config.risk_on)
                and self._recovery_risk_ema >= float(self.config.risk_on)
            ):
                self._phase = self.SUSPICIOUS
                self._suspicious_rounds = 0
                self._stable_rounds = 0
            elif (
                self._recovery_risk_ema <= float(self.config.risk_off)
                and self._risk_ema <= float(self.config.risk_off)
            ):
                self._stable_rounds += 1
            else:
                self._stable_rounds = 0
            if self._stable_rounds >= int(self.config.stable_patience):
                self._phase = self.NORMAL
                self._stable_rounds = 0

    def _safe_reference(
        self,
        current_consensus: torch.Tensor,
        student: torch.Tensor,
        *,
        preemptive_strength: float = 0.0,
    ) -> Tuple[torch.Tensor, float]:
        assert self._trusted_mean is not None and self._trusted_variance is not None
        std = torch.sqrt(self._trusted_variance).clamp_min(float(self.config.minimum_standard_deviation))
        delta = (current_consensus - self._trusted_mean).clamp(
            min=-float(self.config.reference_clip_z) * std,
            max=float(self.config.reference_clip_z) * std,
        )
        safe_consensus = self._trusted_mean + delta
        alpha = {
            self.NORMAL: 0.50 + 0.35 * float(preemptive_strength),
            self.SUSPICIOUS: 0.85,
            # Recovery adapts trusted memory without dropping the protection
            # used when the controller first detected the shift.  As clipped
            # memory catches up, ``memory_excess`` shrinks and purification
            # decays naturally instead of changing discontinuously by phase.
            self.RECOVERY: 0.85,
        }[self._phase]
        reference = alpha * self._trusted_mean + (1.0 - alpha) * safe_consensus
        if self.config.reference_source == "student":
            # The student is another observable response, not trusted memory.
            # Bound its residual by the same historical scale as consensus.
            # The prototype mode consumes the student independently in the
            # state transition and recovery-memory authorization below.  Do
            # not also write the student's current logits into the purification
            # destination: that would feed an already learned trigger bias back
            # into every accepted teacher.
            student_delta = (student - self._trusted_mean).clamp(
                min=-float(self.config.reference_clip_z) * std,
                max=float(self.config.reference_clip_z) * std,
            )
            safe_student = self._trusted_mean + student_delta
            student_weight = 0.25
            reference = (
                (1.0 - student_weight) * reference
                + student_weight * safe_student
            )
        return reference, float(alpha)

    def _recovery_corroboration(
        self,
        center: torch.Tensor,
        student: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Bound recovery drift by independent per-coordinate student evidence.

        A single dot product over the complete proxy response lets broad benign
        agreement hide an unsupported movement on a small proxy/class region.
        Recovery instead keeps only coordinates where the teacher center and
        pre-distillation student move in the same direction from trusted
        memory.  The accepted movement cannot exceed the student's observed
        movement, so the recovery write cannot use the student merely as a
        scalar authorization for a larger teacher shift.
        """

        assert self._trusted_mean is not None and self._trusted_variance is not None
        if student.shape != center.shape:
            raise ValueError("NIABD recovery center and student must share one shape.")
        std = torch.sqrt(self._trusted_variance).clamp_min(
            float(self.config.minimum_standard_deviation)
        )
        center_response = (
            (center - self._trusted_mean) / (std + self.config.epsilon)
        )
        student_response = (
            (student - self._trusted_mean) / (std + self.config.epsilon)
        )
        coordinate_support = (
            (center_response * student_response > 0.0)
            & (
                student_response.abs()
                >= float(self.config.teacher_score_effective_floor)
            )
        )
        bounded_response = torch.sign(center_response) * torch.minimum(
            center_response.abs(),
            student_response.abs(),
        )
        bounded_response = torch.where(
            coordinate_support,
            bounded_response,
            torch.zeros_like(bounded_response),
        )
        corroborated_center = self._trusted_mean + bounded_response * std
        drift_mass = center_response.abs().sum()
        if float(drift_mass.item()) <= float(self.config.epsilon):
            support_fraction = 1.0
        else:
            support_fraction = float(
                (
                    center_response.abs()
                    * coordinate_support.to(dtype=center_response.dtype)
                ).sum().item()
                / float(drift_mass.item())
            )
        require_finite_tensor(
            corroborated_center,
            phase="niabd",
            metric="recovery_corroborated_center",
        )
        return corroborated_center, coordinate_support, support_fraction

    def _update_memory(
        self,
        stacked: torch.Tensor,
        eligible: torch.Tensor,
        *,
        student: Optional[torch.Tensor] = None,
    ) -> bool:
        assert self._trusted_mean is not None and self._trusted_variance is not None
        if _paper_niabd_mode() == 'unprotected-memory':
            return _paper_update_unprotected_memory(self, stacked)
        if not bool(eligible.any().item()) or self._phase == self.SUSPICIOUS:
            return False
        center, variance = self._robust_center_variance(stacked[eligible])
        std = torch.sqrt(self._trusted_variance).clamp_min(float(self.config.minimum_standard_deviation))
        center = center.clamp(
            min=self._trusted_mean - float(self.config.memory_clip_z) * std,
            max=self._trusted_mean + float(self.config.memory_clip_z) * std,
        )
        recovery_coordinate_support: Optional[torch.Tensor] = None
        if self._phase == self.RECOVERY:
            if student is None:
                return False
            # A compact teacher cohort alone cannot authorize trusted-memory
            # drift.  Corroboration is coordinate-local: unsupported class
            # directions neither move the mean nor inflate its variance.
            center, recovery_coordinate_support, support_fraction = (
                self._recovery_corroboration(center, student)
            )
            if (
                not bool(recovery_coordinate_support.any().item())
                or support_fraction
                < float(self.config.consensus_recovery_fraction)
            ):
                return False
        eta = (
            float(self.config.effective_normal_memory_lr)
            if self._phase == self.NORMAL
            else float(self.config.recovery_memory_lr)
        )
        new_mean = (1.0 - eta) * self._trusted_mean + eta * center
        variance = variance.clamp_min(
            float(self.config.minimum_standard_deviation) ** 2
        )
        variance = torch.minimum(
            variance,
            (std * (1.0 + float(self.config.memory_clip_z))).square(),
        )
        proposed_variance = (
            (1.0 - eta) * self._trusted_variance + eta * variance
        )
        new_variance = (
            proposed_variance
            if recovery_coordinate_support is None
            else torch.where(
                recovery_coordinate_support,
                proposed_variance,
                self._trusted_variance,
            )
        )
        require_finite_tensor(new_mean, phase="niabd", metric="trusted_mean_update")
        require_finite_tensor(new_variance, phase="niabd", metric="trusted_variance_update")
        self._set_memory(new_mean, new_variance)
        self._observation_count += int(eligible.sum().item()) * int(stacked.shape[1])
        self._eligible_teacher_observations += int(eligible.sum().item()) * int(stacked.shape[1])
        self._memory_update_rounds += 1
        return True

    def _update_thresholds(self, abs_deviation: torch.Tensor, eligible: torch.Tensor) -> str:
        assert self._thresholds is not None
        if not bool(eligible.any().item()):
            return "frozen_no_eligible"
        exposure = torch.quantile(
            abs_deviation[eligible].reshape(-1, abs_deviation.shape[-1]),
            float(self.config.threshold_exposure_quantile),
            dim=0,
        )
        thresholds = self._thresholds
        if self._phase == self.SUSPICIOUS:
            delta = torch.full_like(thresholds, -float(self.config.threshold_decay))
            mode = "suspicious_downward_only"
        elif self._phase == self.RECOVERY:
            target = exposure.clamp(
                min=float(self.config.minimum_threshold),
                max=float(self.config.maximum_threshold),
            )
            delta = (target - thresholds).clamp(
                min=-float(self.config.threshold_decay),
                max=float(self.config.threshold_upward_step_limit),
            )
            mode = "recovery_clipped_recalibration"
        else:
            raw = float(self.config.potentiation_balance) * torch.relu(exposure - thresholds)
            raw = raw.clamp_max(float(self.config.threshold_upward_step_limit))
            depression = (1.0 - float(self.config.potentiation_balance)) * float(self.config.threshold_decay)
            delta = torch.where(exposure > thresholds, raw, torch.full_like(thresholds, -depression))
            mode = "normal_robust_exposure"
        updated = (thresholds + float(self.config.threshold_learning_rate) * delta).clamp(
            min=float(self.config.minimum_threshold), max=float(self.config.maximum_threshold)
        )
        require_finite_tensor(updated, phase="niabd", metric="threshold_update")
        self._thresholds = updated
        return mode

    def _record_tuple(
        self,
        teacher_knowledge: Sequence[TeacherKnowledge],
        metrics: Dict[str, torch.Tensor],
        abs_deviation: torch.Tensor,
        suppression: torch.Tensor,
        memory_updated: bool,
        threshold_mode: str,
    ) -> Tuple[TeacherDefenseRecord, ...]:
        eligible = metrics["eligible"]
        return tuple(
            TeacherDefenseRecord(
                client_id=int(item.metadata.client_id),
                anomaly_fraction=float(metrics["anomaly_fraction"][index].item()),
                mean_abs_deviation=float(abs_deviation[index].mean().item()),
                max_abs_deviation=float(abs_deviation[index].max().item()),
                mean_suppression=float(suppression[index].mean().item()),
                memory_eligible=bool(eligible[index].item()),
                teacher_memory_score=float(metrics["teacher_memory_score"][index].item()),
                high_quantile_deviation=float(metrics["high_quantile_deviation"][index].item()),
                mean_excess=float(metrics["mean_excess"][index].item()),
                consensus_deviation=float(metrics["consensus_deviation"][index].item()),
                phase=self._phase,
                round_risk=float(self._round_risk),
                risk_ema=float(self._risk_ema),
                consensus_shift=float(self._consensus_shift),
                eligible_ratio=float(self._eligible_ratio),
                trusted_memory_frozen=bool(self._phase == self.SUSPICIOUS and _paper_niabd_mode() != "unprotected-memory"),
                trusted_memory_updated=bool(memory_updated),
                threshold_update_mode=threshold_mode,
                reference_trusted_weight=float(self._reference_trusted_weight),
                recovery_stable_rounds=int(self._stable_rounds),
            )
            for index, item in enumerate(teacher_knowledge)
        )

    _reference_trusted_weight = 0.5

    def _metrics(
        self,
        *,
        warmup: float,
        reason: str,
        prototype_updated: bool,
        candidate_count: int,
        memory_eligible: int,
        anomaly_fraction: float,
        mean_suppression: float,
        teacher_metrics: Optional[Dict[str, torch.Tensor]],
        threshold_mode: str,
    ) -> Dict[str, object]:
        assert self._thresholds is not None
        if teacher_metrics is None:
            score_mean = score_median = score_mad = high = excess = consensus = float("nan")
        else:
            scores = teacher_metrics["teacher_memory_score"]
            score_mean = float(scores.mean().item())
            score_median = float(torch.median(scores).item())
            score_mad = float(torch.median((scores - torch.median(scores)).abs()).item())
            high = float(teacher_metrics["high_quantile_deviation"].mean().item())
            excess = float(teacher_metrics["mean_excess"].mean().item())
            consensus = float(teacher_metrics["consensus_deviation"].mean().item())
        return {
            "warmup": float(warmup),
            "prototype_updated": float(prototype_updated),
            "prototype_observations": float(self._observation_count),
            "threshold_mean": float(self._thresholds.mean().item()),
            "threshold_min": float(self._thresholds.min().item()),
            "threshold_max": float(self._thresholds.max().item()),
            "anomaly_fraction": float(anomaly_fraction),
            "mean_suppression": float(mean_suppression),
            "memory_eligible_teachers": int(memory_eligible),
            "niabd_algorithm_version": self.algorithm_version,
            "result_schema_version": self.result_schema_version,
            "niabd_prototype_update_reason": reason,
            "niabd_memory_candidate_teachers": int(candidate_count),
            "niabd_teacher_score_mean": score_mean,
            "niabd_teacher_score_median": score_median,
            "niabd_teacher_score_mad": score_mad,
            "niabd_high_quantile_deviation": high,
            "niabd_mean_excess": excess,
            "niabd_consensus_deviation": consensus,
            "niabd_current_consensus_drift": float(self._consensus_shift),
            "niabd_all_ineligible_round": float(memory_eligible == 0),
            "niabd_consecutive_frozen_rounds": int(self._consecutive_frozen_rounds),
            "niabd_effective_memory_weight": float(
                self.config.effective_normal_memory_lr
                if prototype_updated and self._phase == self.NORMAL
                else self.config.recovery_memory_lr if prototype_updated else 0.0
            ),
            "niabd_eligible_teacher_observations": int(self._eligible_teacher_observations),
            "niabd_memory_update_rounds": int(self._memory_update_rounds),
            "niabd_defense_available": True,
            "niabd_purification_applied": True,
            "niabd_memory_updated": bool(prototype_updated),
            "niabd_phase": self._phase,
            "niabd_round_risk": float(self._round_risk),
            "niabd_minority_risk": float(self._minority_risk),
            "niabd_risk_ema": float(self._risk_ema),
            "niabd_recovery_risk": float(self._recovery_risk),
            "niabd_recovery_risk_ema": float(self._recovery_risk_ema),
            "niabd_consensus_shift": float(self._consensus_shift),
            "niabd_eligible_ratio": float(self._eligible_ratio),
            "niabd_trusted_memory_frozen": bool(self._phase == self.SUSPICIOUS and _paper_niabd_mode() != "unprotected-memory"),
            "niabd_trusted_memory_updated": bool(prototype_updated),
            "niabd_threshold_update_mode": threshold_mode,
            "niabd_reference_trusted_weight": float(self._reference_trusted_weight),
            "niabd_recovery_stable_rounds": int(self._stable_rounds),
        }

    def purify(
        self,
        *,
        teacher_knowledge: Sequence[TeacherKnowledge],
        student_logits: torch.Tensor,
        proxy_labels: torch.Tensor,
        current_round: int,
        reference_knowledge: Optional[Sequence[TeacherKnowledge]] = None,
    ) -> DefenseResult:
        del proxy_labels
        if int(current_round) <= 0:
            raise ValueError("current_round must be positive.")
        if not teacher_knowledge:
            raise ValueError("NIABD requires at least one action teacher.")

        action_knowledge = tuple(teacher_knowledge)
        reference_items = tuple(reference_knowledge or action_knowledge)
        action_ids = [int(item.metadata.client_id) for item in action_knowledge]
        reference_ids = [int(item.metadata.client_id) for item in reference_items]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("NIABD action teacher IDs must be unique.")
        if len(set(reference_ids)) != len(reference_ids):
            raise ValueError("NIABD reference teacher IDs must be unique.")
        reference_index = {client_id: index for index, client_id in enumerate(reference_ids)}
        missing_action = [client_id for client_id in action_ids if client_id not in reference_index]
        if missing_action:
            raise ValueError(
                "NIABD reference cohort must contain every action teacher; "
                f"missing={missing_action}."
            )

        action_stacked, original_dtypes, action_offsets = self._stack_knowledge(
            action_knowledge
        )
        same_reference = (
            len(reference_items) == len(action_knowledge)
            and all(
                left is right
                for left, right in zip(reference_items, action_knowledge)
            )
        )
        if same_reference:
            reference_stacked = action_stacked
        else:
            reference_stacked, _, _ = self._stack_knowledge(reference_items)
        if action_stacked.shape[1:] != reference_stacked.shape[1:]:
            raise ValueError("NIABD action/reference cohorts must share one proxy shape.")
        action_reference_indices = torch.tensor(
            [reference_index[client_id] for client_id in action_ids],
            dtype=torch.long,
        )

        student = self._to_cpu_float(student_logits, name="student_logits")
        if student.shape != action_stacked.shape[1:]:
            raise ValueError("NIABD student and teacher logits must share a proxy shape.")
        student = student - student.mean(dim=-1, keepdim=True)
        require_finite_tensor(student, phase="niabd", metric="centered_student_logits")
        self._validate_memory_shape(student.shape)

        reference_candidates, warmup_reason = self._warmup_candidates(
            reference_stacked,
            student=student,
        )
        action_candidates = reference_candidates.index_select(0, action_reference_indices)
        if self._trusted_mean is None:
            if warmup_reason != "warmup_robust_update":
                self._consecutive_frozen_rounds += 1
                return self._warmup_result(
                    action_knowledge,
                    action_candidates,
                    warmup_reason,
                )
            self._initialize_memory(reference_stacked[reference_candidates])
            return self._warmup_result(
                action_knowledge,
                action_candidates,
                "warmup_robust_update",
            )
        assert (
            self._trusted_mean is not None
            and self._trusted_variance is not None
            and self._thresholds is not None
        )
        if int(current_round) <= int(self.config.warmup_rounds):
            updated = self._update_memory(reference_stacked, reference_candidates)
            self._consecutive_frozen_rounds = (
                0 if updated else self._consecutive_frozen_rounds + 1
            )
            return self._warmup_result(
                action_knowledge,
                action_candidates,
                "warmup_robust_update" if updated else warmup_reason,
            )

        previous_mean = self._trusted_mean
        previous_variance = self._trusted_variance
        std = torch.sqrt(previous_variance).clamp_min(
            float(self.config.minimum_standard_deviation)
        )
        reference_abs_deviation = (
            (reference_stacked - previous_mean.unsqueeze(0))
            / (std.unsqueeze(0) + self.config.epsilon)
        ).abs()
        current_consensus = torch.median(reference_stacked, dim=0).values
        current_mad = torch.median(
            (reference_stacked - current_consensus.unsqueeze(0)).abs(),
            dim=0,
        ).values
        current_scale = torch.maximum(
            _ROBUST_MAD_SCALE * current_mad,
            torch.full_like(
                current_mad,
                float(self.config.minimum_standard_deviation),
            ),
        )
        reference_consensus_z = (
            (reference_stacked - current_consensus.unsqueeze(0)).abs()
            / (current_scale.unsqueeze(0) + self.config.epsilon)
        )
        reference_metrics = self._teacher_metrics(
            reference_abs_deviation,
            reference_consensus_z,
        )
        reference_eligible = reference_metrics["eligible"]
        self._eligible_ratio = float(reference_eligible.float().mean().item())

        consensus_shift_tensor = (
            (current_consensus - previous_mean).abs()
            / (std + self.config.epsilon)
        )
        self._consensus_shift = float(
            torch.quantile(consensus_shift_tensor.reshape(-1), 0.95).item()
        )
        anomaly_fraction = float(
            (
                reference_abs_deviation
                > self._thresholds.view(1, 1, -1)
            )
            .float()
            .mean()
            .item()
        )
        risk_components = [
            self._consensus_shift / float(self.config.benign_deviation_limit),
            anomaly_fraction
            / max(
                float(self.config.maximum_memory_anomaly_fraction),
                self.config.epsilon,
            ),
            1.0 - self._eligible_ratio,
            float(torch.median(reference_metrics["teacher_memory_score"]).item())
            / float(self.config.teacher_score_beta),
        ]
        self._round_risk = float(max(0.0, max(risk_components)))

        # Recovery risk intentionally ignores distance to frozen historical
        # memory.  It answers a different question: does the *current* robust
        # cohort still contain a material outlier faction?  A collective benign
        # training drift therefore permits RECOVERY, while a minority backdoor
        # faction remains visible through consensus deviation.
        consensus_teacher_deviation = reference_metrics["consensus_deviation"]
        consensus_outlier_fraction = float(
            (
                consensus_teacher_deviation
                > float(self.config.benign_deviation_limit)
            )
            .float()
            .mean()
            .item()
        )
        median_consensus_deviation = float(
            torch.median(consensus_teacher_deviation).item()
        )
        recovery_required = self._required_consensus_teachers(
            int(reference_stacked.shape[0])
        )
        anchored_recovery = self._student_anchored_candidates(
            reference_stacked,
            student,
            recovery_required,
            enforce_absolute_distance=False,
        )
        anchored_recovery_ready = (
            int(reference_stacked.shape[0])
            >= int(self.config.minimum_consensus_teachers)
            and int(anchored_recovery.sum().item()) >= recovery_required
        )
        anchored_consensus: Optional[torch.Tensor] = None
        if anchored_recovery_ready:
            anchored_consensus, _ = self._robust_center_variance(
                reference_stacked[anchored_recovery]
            )
        # Recovery asks whether the current cohort contains the configured
        # compact majority, rather than whether it has no more than the much
        # smaller historical-memory anomaly budget.  Reusing
        # ``maximum_memory_anomaly_fraction`` here made two ordinary non-IID
        # outliers in a 20-client cohort sufficient to prevent recovery
        # forever.  The memory gate below still excludes those outliers; this
        # risk only decides whether a clipped majority update may begin.
        allowed_outlier_fraction = max(
            1.0 - float(self.config.consensus_recovery_fraction),
            1.0 / float(reference_stacked.shape[0]),
        )
        outlier_excess = max(
            0.0,
            consensus_outlier_fraction - allowed_outlier_fraction,
        ) / max(allowed_outlier_fraction, self.config.epsilon)
        median_excess = max(
            0.0,
            median_consensus_deviation
            - float(self.config.benign_deviation_limit),
        ) / float(self.config.benign_deviation_limit)
        self._recovery_risk = (
            0.0
            if anchored_recovery_ready
            else float(
                max(
                    0.0,
                    outlier_excess,
                    median_excess,
                )
            )
        )
        # Minority protection and majority recovery answer different
        # questions.  Recovery may tolerate up to the configured compact-
        # majority complement, but that tolerance must not make a smaller,
        # consistently abnormal faction invisible to continuous purification.
        localized_history = reference_metrics["localized_tail_deviation"]
        localized_current = torch.maximum(
            consensus_teacher_deviation,
            torch.quantile(
                reference_consensus_z,
                float(self.config.memory_quantile),
                dim=1,
            ).amax(dim=1),
        )
        corroborated_minority = (
            (localized_history > float(self.config.benign_deviation_limit))
            & (localized_current > float(self.config.benign_deviation_limit))
        )
        one_teacher_fraction = 1.0 / float(reference_stacked.shape[0])
        minority_fraction = float(
            corroborated_minority.float().mean().item()
        )
        minority_scale = max(
            float(self.config.maximum_memory_anomaly_fraction),
            one_teacher_fraction,
            float(self.config.epsilon),
        )
        self._minority_risk = max(
            0.0,
            minority_fraction - one_teacher_fraction,
        ) / minority_scale
        recovery_consensus = (
            anchored_consensus
            if anchored_consensus is not None
            else current_consensus
        )
        (
            _,
            recovery_coordinate_support,
            recovery_support_fraction,
        ) = self._recovery_corroboration(
            recovery_consensus,
            student,
        )
        student_supports_drift = (
            anchored_recovery_ready
            and recovery_support_fraction
            >= float(self.config.consensus_recovery_fraction)
        )
        self._transition(
            self._round_risk,
            self._recovery_risk,
            student_supports_drift=student_supports_drift,
        )

        # The state transition needs sustained evidence, but purification can
        # react continuously to a strong current-cohort outlier faction. Both
        # historical risk and present-cohort disagreement must corroborate the
        # change; common benign drift alone contributes no protection boost.
        preemptive_strength = 0.0
        if self._phase == self.NORMAL:
            corroborated_risk = min(self._round_risk, self._minority_risk)
            preemptive_strength = max(
                0.0,
                min(
                    1.0,
                    corroborated_risk / float(self.config.risk_on) - 1.0,
                ),
            )
        reference, alpha = self._safe_reference(
            current_consensus,
            student,
            preemptive_strength=preemptive_strength,
        )
        self._reference_trusted_weight = float(alpha)

        action_abs_deviation = reference_abs_deviation.index_select(
            0, action_reference_indices
        )
        action_consensus_z = reference_consensus_z.index_select(
            0, action_reference_indices
        )
        action_metrics = {
            key: value.index_select(0, action_reference_indices)
            for key, value in reference_metrics.items()
        }
        threshold_view = self._thresholds.view(1, 1, -1)
        memory_excess = torch.relu(action_abs_deviation - threshold_view)
        consensus_excess = torch.relu(
            action_consensus_z
            - float(self.config.consensus_purification_threshold)
        )
        # Historical neuron excess still gates every correction.  Corroborate
        # it at either the neuron or teacher level: a dispersed current cohort
        # must not veto an anomaly already detected by the full-reference
        # robust teacher score.  Common drift has no teacher-score excess.
        teacher_excess = torch.relu(
            action_metrics["teacher_memory_score"]
            - float(self.config.teacher_score_beta)
        ).view(-1, 1, 1)
        corroborating_excess = torch.maximum(consensus_excess, teacher_excess)
        purification_excess = torch.minimum(memory_excess, corroborating_excess)
        if self._phase == self.SUSPICIOUS:
            # A coordinated shift can agree with its own current consensus.
            # Once the observable controller protects historical memory, that
            # consensus must not veto correction of historical neuron excess.
            # Use the existing phase trust; RECOVERY retains consensus-led
            # drift adaptation and the original clipped memory update path.
            purification_excess = torch.maximum(
                purification_excess, float(alpha) * memory_excess
            )
        elif self._phase == self.RECOVERY:
            # A strict-majority teacher may bypass historical correction only
            # on proxy/class coordinates independently corroborated by the
            # pre-distillation student.  Teacher-level membership is not enough
            # to excuse a localized class direction hidden by broad agreement.
            action_recovery_majority = (
                anchored_recovery.index_select(0, action_reference_indices)
                & (
                    action_metrics["teacher_memory_score"]
                    <= float(self.config.teacher_score_beta)
                )
            ).view(-1, 1, 1)
            historical_protection = torch.maximum(
                purification_excess,
                float(alpha) * memory_excess,
            )
            recovery_bypass = (
                action_recovery_majority
                & recovery_coordinate_support.unsqueeze(0)
            )
            purification_excess = torch.where(
                recovery_bypass,
                purification_excess,
                historical_protection,
            )
        elif preemptive_strength > 0.0:
            purification_excess = torch.maximum(
                purification_excess,
                float(alpha) * preemptive_strength * memory_excess,
            )
        # Ablate purification reference/evidence only. Retain state machine and information modulation.
        _paper_mode = _paper_niabd_mode()
        if _paper_mode == 'historical-only-purification':
            reference = self._trusted_mean
            purification_excess = memory_excess
            self._reference_trusted_weight = 1.0
        elif _paper_mode == 'consensus-only-purification':
            reference = current_consensus
            purification_excess = consensus_excess
            self._reference_trusted_weight = 0.0
        if int(action_stacked.shape[-1]) > 1:
            # A logit deviation on a nearly uniform proxy response provides
            # little evidence of a class-level prediction change. Preserve
            # strong, localized anomaly correction while avoiding large
            # corrections to weakly informative non-IID teacher responses.
            log_probabilities = torch.log_softmax(action_stacked, dim=-1)
            probabilities = log_probabilities.exp()
            normalized_information = (
                1.0
                + (probabilities * log_probabilities).sum(dim=-1)
                / log(float(action_stacked.shape[-1]))
            ).clamp(0.0, 1.0)
            information_weight = normalized_information.sqrt().unsqueeze(-1)
            protection_level = (
                1.0
                if self._phase == self.SUSPICIOUS
                else float(alpha)
                if self._phase == self.RECOVERY
                else preemptive_strength
                if self._phase == self.NORMAL
                else 0.0
            )
            purification_excess = purification_excess * (
                information_weight
                + (1.0 - information_weight) * float(protection_level)
            )
        weights = torch.exp(
            -(purification_excess.square())
            / (2.0 * float(self.config.transition_smoothness) ** 2)
        )
        purified = (
            weights * action_stacked
            + (1.0 - weights) * reference.unsqueeze(0)
        )
        purified = purified - purified.mean(dim=-1, keepdim=True)
        # Preserve byte-level benign behavior where no class coordinate was
        # changed.  For a purified row, keep the canonical zero-mean gauge so a
        # large, probability-irrelevant sender offset cannot re-enter the
        # downstream numeric range after class-dependent interpolation.
        row_was_purified = (
            (1.0 - weights).amax(dim=-1, keepdim=True)
            > float(self.config.epsilon)
        )
        purified = torch.where(
            row_was_purified,
            purified,
            purified + action_offsets,
        )
        require_finite_tensor(purified, phase="niabd", metric="purified_logits")

        insufficient_consensus = (
            self._phase in {self.NORMAL, self.RECOVERY}
            and (
                int(reference_stacked.shape[0])
                < int(self.config.minimum_consensus_teachers)
                or int(reference_eligible.sum().item())
                < self._required_consensus_teachers(
                    int(reference_stacked.shape[0])
                )
            )
        )
        update_mask = reference_eligible.clone()
        consensus_recovery = False
        if insufficient_consensus:
            recovery_candidates, recovery_reason = self._warmup_candidates(
                reference_stacked,
                student=student,
                trim_for_recovery=True,
            )
            required = self._required_consensus_teachers(
                int(reference_stacked.shape[0])
            )
            if (
                recovery_reason == "warmup_robust_update"
                and int(recovery_candidates.sum().item()) >= required
                and self._recovery_risk_ema <= float(self.config.risk_off)
            ):
                # In RECOVERY this mask is only a proposal. _update_memory
                # additionally requires the independently trained student's
                # standardized response to support the same drift direction,
                # and applies the lower recovery learning rate.
                update_mask = recovery_candidates
                consensus_recovery = self._phase == self.NORMAL
            else:
                update_mask = torch.zeros_like(reference_eligible)
        if _paper_niabd_mode() == 'unprotected-memory':
            update_mask = torch.ones_like(reference_eligible, dtype=torch.bool)
        memory_updated = self._update_memory(
            reference_stacked,
            update_mask,
            student=student,
        )
        if memory_updated:
            self._consecutive_frozen_rounds = 0
        else:
            self._consecutive_frozen_rounds += 1
        threshold_mode = (
            "frozen_insufficient_consensus"
            if insufficient_consensus
            else self._update_thresholds(
                reference_abs_deviation,
                reference_eligible,
            )
        )
        reason = {
            self.NORMAL: (
                "consensus_drift_update"
                if consensus_recovery and memory_updated
                else "normal_eligible_update"
                if memory_updated
                else "normal_no_safe_candidate"
            ),
            self.SUSPICIOUS: (
                "freeze_no_safe_candidate"
                if not bool(reference_eligible.any().item())
                else "suspicious_memory_frozen"
            ),
            self.RECOVERY: (
                "recovery_student_corroborated_update"
                if memory_updated
                else "recovery_no_safe_candidate"
            ),
        }[self._phase]
        if _paper_niabd_mode() == 'unprotected-memory':
            reason = 'paper_unprotected_all_reference_ema'
        action_eligible = action_metrics["eligible"]
        records = self._record_tuple(
            action_knowledge,
            action_metrics,
            action_abs_deviation,
            1.0 - weights,
            memory_updated,
            threshold_mode,
        )
        metrics = self._metrics(
            warmup=0.0,
            reason=reason,
            prototype_updated=memory_updated,
            candidate_count=int(update_mask.sum().item()),
            memory_eligible=int(action_eligible.sum().item()),
            anomaly_fraction=anomaly_fraction,
            mean_suppression=float((1.0 - weights).mean().item()),
            teacher_metrics=action_metrics,
            threshold_mode=threshold_mode,
        )
        metrics.update(
            {
                "niabd_reference_teachers": int(reference_stacked.shape[0]),
                "niabd_action_teachers": int(action_stacked.shape[0]),
                "niabd_recovery_risk": float(self._recovery_risk),
                "niabd_recovery_risk_ema": float(self._recovery_risk_ema),
                "niabd_minority_risk": float(self._minority_risk),
                "niabd_student_supports_drift": bool(student_supports_drift),
            }
        )
        return DefenseResult(
            method=self.name,
            purified_knowledge=tuple(
                TeacherKnowledge(
                    metadata=item.metadata,
                    logits=purified[index]
                    .to(dtype=original_dtypes[index])
                    .clone(),
                )
                for index, item in enumerate(action_knowledge)
            ),
            records=records,
            metrics=metrics,
        )

    def _warmup_result(
        self,
        teacher_knowledge: Sequence[TeacherKnowledge],
        candidates: torch.Tensor,
        reason: str,
    ) -> DefenseResult:
        records = tuple(
            TeacherDefenseRecord(
                client_id=int(item.metadata.client_id),
                anomaly_fraction=float("nan"),
                mean_abs_deviation=float("nan"),
                max_abs_deviation=float("nan"),
                mean_suppression=0.0,
                memory_eligible=bool(candidates[index].item()),
                phase=self._phase,
                round_risk=float(self._round_risk),
                risk_ema=float(self._risk_ema),
                consensus_shift=float(self._consensus_shift),
                eligible_ratio=float(self._eligible_ratio),
                trusted_memory_frozen=False,
                trusted_memory_updated=bool(
                    self._trusted_mean is not None and candidates.any().item()
                ),
                threshold_update_mode="warmup_frozen",
                reference_trusted_weight=0.5,
                recovery_stable_rounds=int(self._stable_rounds),
            )
            for index, item in enumerate(teacher_knowledge)
        )
        initialized = self._trusted_mean is not None
        memory_updated = bool(initialized and candidates.any().item())
        threshold_mean = float(self._thresholds.mean().item()) if self._thresholds is not None else float("nan")
        metrics = {
            "warmup": 1.0,
            "prototype_updated": float(memory_updated),
            "prototype_observations": float(self._observation_count),
            "threshold_mean": threshold_mean,
            "threshold_min": float(self._thresholds.min().item()) if self._thresholds is not None else float("nan"),
            "threshold_max": float(self._thresholds.max().item()) if self._thresholds is not None else float("nan"),
            "anomaly_fraction": float("nan"),
            "mean_suppression": 0.0,
            "memory_eligible_teachers": int(candidates.sum().item()),
            "niabd_algorithm_version": self.algorithm_version,
            "result_schema_version": self.result_schema_version,
            "niabd_prototype_update_reason": reason,
            "niabd_memory_candidate_teachers": int(candidates.sum().item()),
            "niabd_teacher_score_mean": float("nan"),
            "niabd_teacher_score_median": float("nan"),
            "niabd_teacher_score_mad": float("nan"),
            "niabd_high_quantile_deviation": float("nan"),
            "niabd_mean_excess": float("nan"),
            "niabd_consensus_deviation": float("nan"),
            "niabd_current_consensus_drift": 0.0,
            "niabd_all_ineligible_round": float(not bool(candidates.any().item())),
            "niabd_consecutive_frozen_rounds": int(self._consecutive_frozen_rounds),
            "niabd_effective_memory_weight": 0.0,
            "niabd_eligible_teacher_observations": int(self._eligible_teacher_observations),
            "niabd_memory_update_rounds": int(self._memory_update_rounds),
            "niabd_defense_available": initialized,
            "niabd_purification_applied": False,
            "niabd_memory_updated": memory_updated,
            "niabd_phase": self._phase,
            "niabd_round_risk": float(self._round_risk),
            "niabd_minority_risk": float(self._minority_risk),
            "niabd_risk_ema": float(self._risk_ema),
            "niabd_recovery_risk": float(self._recovery_risk),
            "niabd_recovery_risk_ema": float(self._recovery_risk_ema),
            "niabd_consensus_shift": float(self._consensus_shift),
            "niabd_eligible_ratio": float(self._eligible_ratio),
            "niabd_trusted_memory_frozen": False,
            "niabd_trusted_memory_updated": memory_updated,
            "niabd_threshold_update_mode": "warmup_frozen",
            "niabd_reference_trusted_weight": 0.5,
            "niabd_recovery_stable_rounds": int(self._stable_rounds),
        }
        return DefenseResult(
            method=self.name,
            purified_knowledge=tuple(teacher_knowledge),
            records=records,
            metrics=metrics,
        )
