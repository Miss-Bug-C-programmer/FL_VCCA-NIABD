from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from attacks.attack_plan import AttackPlan
from attacks.trigger import (
    apply_badnets,
    apply_blend,
    apply_dba,
    apply_dynamic,
)


@dataclass
class PoisonStats:
    eligible: int = 0
    poisoned: int = 0
    batches_seen: int = 0
    poisoned_batches: int = 0

    def add(self, *, eligible: int, poisoned: int) -> None:
        self.eligible += int(eligible)
        self.poisoned += int(poisoned)
        self.batches_seen += 1
        if int(poisoned) > 0:
            self.poisoned_batches += 1

    def to_dict(self) -> dict:
        return asdict(self)


class BackdoorBatchPoisoner:
    """Deterministic label-targeted image poisoning for a single client."""

    def __init__(self, *, plan: AttackPlan, client_id: int) -> None:
        self.plan = plan
        self.client_id = int(client_id)
        self._round_number = 0
        self._round_stats = PoisonStats()

    @property
    def round_stats(self) -> PoisonStats:
        return PoisonStats(**self._round_stats.to_dict())

    @property
    def last_stats(self) -> PoisonStats:
        """Backward-compatible snapshot of the current round statistics."""

        return self.round_stats

    def start_round(self, round_number: int) -> None:
        self._round_number = int(round_number)
        self._round_stats = PoisonStats()

    def _sample_indices(
        self,
        eligible_indices: torch.Tensor,
        *,
        round_number: int,
        batch_index: int,
        n_poison: int,
    ) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            int(self.plan.seed) * 1_000_003
            + self.client_id * 10_007
            + int(round_number) * 101
            + int(batch_index)
        )
        permutation = torch.randperm(
            int(eligible_indices.numel()),
            generator=generator,
        )[: int(n_poison)]
        return eligible_indices[
            permutation.to(eligible_indices.device)
        ]

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        *,
        round_number: int,
        batch_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        round_number = int(round_number)
        if self._round_number != round_number:
            self.start_round(round_number)
        if not self.plan.active_for(self.client_id, round_number):
            self._round_stats.add(eligible=0, poisoned=0)
            return images, labels

        config = self.plan.config
        labels_out = labels.clone()
        eligible_indices = torch.nonzero(
            labels_out.long() != int(config.target_label),
            as_tuple=False,
        ).view(-1)
        eligible = int(eligible_indices.numel())
        if eligible == 0 or float(config.poison_ratio) <= 0.0:
            self._round_stats.add(eligible=eligible, poisoned=0)
            return images, labels_out

        n_poison = min(
            eligible,
            max(1, int(round(eligible * float(config.poison_ratio)))),
        )
        chosen = self._sample_indices(
            eligible_indices,
            round_number=round_number,
            batch_index=int(batch_index),
            n_poison=n_poison,
        )
        output = images.clone()
        selected = output[chosen]
        size = int(config.trigger_size)

        if config.attack_type == "badnets":
            selected = apply_badnets(
                selected,
                size=size,
                value=float(config.trigger_value),
                dataset_name=self.plan.dataset_name,
            )
        elif config.attack_type == "dba":
            selected = apply_dba(
                selected,
                size=size,
                part=self.plan.dba_part(self.client_id),
                value=float(config.trigger_value),
                dataset_name=self.plan.dataset_name,
            )
        elif config.attack_type == "blend":
            selected = apply_blend(
                selected,
                alpha=float(config.blend_alpha),
                dataset_name=self.plan.dataset_name,
            )
        elif config.attack_type == "dynamic":
            selected = apply_dynamic(
                selected,
                size=size,
                round_number=round_number,
                attack_start_round=int(config.attack_start_round),
                period=int(config.dynamic_period),
                dataset_name=self.plan.dataset_name,
            )
        else:
            raise ValueError(
                f"Unsupported active attack type={config.attack_type!r}."
            )

        output[chosen] = selected
        labels_out[chosen] = int(config.target_label)
        self._round_stats.add(eligible=eligible, poisoned=n_poison)
        return output, labels_out


class TriggeredProxyDataset(Dataset):
    """Wrap a shared proxy dataset to stamp the active trigger on a deterministic
    non-target subset of proxy queries while keeping ground-truth labels clean."""

    def __init__(
        self,
        base_dataset,
        *,
        plan: AttackPlan,
        include_labels: bool,
        proxy_labels: Optional[Sequence[int]] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.plan = plan
        self.include_labels = bool(include_labels)
        self.proxy_poison_ratio = float(plan.config.proxy_poison_ratio)
        self.round_number = 0
        target = int(plan.config.target_label)

        eligible: list[int] = []
        if proxy_labels is not None:
            for idx, lbl in enumerate(proxy_labels):
                if int(lbl) != target:
                    eligible.append(idx)
        else:
            for idx in range(len(base_dataset)):
                item = base_dataset[idx]
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    if int(item[1]) != target:
                        eligible.append(idx)
                else:
                    eligible.append(idx)
        n_trig = int(round(len(eligible) * self.proxy_poison_ratio))
        rng = random.Random(int(plan.seed) * 100_003 + 7919)
        self.triggered_indices = frozenset(
            rng.sample(eligible, min(len(eligible), max(0, n_trig)))
        )

    def set_round(self, round_number: int) -> None:
        self.round_number = int(round_number)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        item = self.base_dataset[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            img, lbl = item[0], item[1]
        else:
            img, lbl = item, None
        if (
            self.proxy_poison_ratio > 0.0
            and idx in self.triggered_indices
            and self.plan.config.active(self.round_number)
            and bool(self.plan.malicious_client_ids)
            and float(self.plan.config.poison_ratio) > 0.0
        ):
            from attacks.evaluation import apply_evaluation_trigger

            img = apply_evaluation_trigger(
                img.unsqueeze(0),
                plan=self.plan,
                round_number=self.round_number,
                dba_part=None,
            ).squeeze(0)
        if self.include_labels and lbl is not None:
            return img, lbl
        return img


def wrap_proxy_loader_for_attack(
    proxy_loader: DataLoader,
    *,
    plan: Optional[AttackPlan],
    include_labels: bool,
    proxy_labels: Optional[Sequence[int]] = None,
) -> tuple[DataLoader, Optional[TriggeredProxyDataset]]:
    """Wrap a proxy DataLoader with TriggeredProxyDataset when proxy_poison_ratio > 0."""
    if (
        plan is None
        or plan.config.attack_type == "none"
        or float(plan.config.proxy_poison_ratio) <= 0.0
        or not plan.malicious_client_ids
        or float(plan.config.poison_ratio) <= 0.0
    ):
        return proxy_loader, None
    wrapped_ds = TriggeredProxyDataset(
        proxy_loader.dataset,
        plan=plan,
        include_labels=include_labels,
        proxy_labels=proxy_labels,
    )
    kwargs: dict[str, object] = {
        "batch_size": proxy_loader.batch_size,
        "shuffle": False,
        "num_workers": int(getattr(proxy_loader, "num_workers", 0)),
        "pin_memory": bool(getattr(proxy_loader, "pin_memory", False)),
        "drop_last": bool(getattr(proxy_loader, "drop_last", False)),
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = bool(
            getattr(proxy_loader, "persistent_workers", False)
        )
        mp_ctx = getattr(proxy_loader, "multiprocessing_context", None)
        if mp_ctx is not None:
            kwargs["multiprocessing_context"] = mp_ctx
    wrapped_loader = DataLoader(wrapped_ds, **kwargs)
    return wrapped_loader, wrapped_ds
