import math
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from attacks import (
    AttackConfig,
    AttackPlan,
    TriggeredProxyDataset,
    evaluate_backdoor_suite,
    evaluate_teacher_stage_asrs,
    wrap_proxy_loader_for_attack,
)
from result_schema import validate_accuracy_metrics


class _FixedLogitModel(nn.Module):
    def __init__(self, target_on_bright: bool = False):
        super().__init__()
        self.target_on_bright = target_on_bright
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        logits = torch.full((bsz, 4), -2.0, device=x.device)
        # Predict class based on channel 0 mean (clean samples encode true label in [0,0] pixel)
        if self.target_on_bright:
            bright = x[:, :, -4:, -4:].mean(dim=(1, 2, 3)) > 0.5
            logits[bright, 0] = 5.0
            logits[~bright, 1] = 5.0
        else:
            logits[:, 1] = 5.0
        return logits


class _SimpleClient:
    def __init__(self, client_id: int, model: nn.Module):
        self.client_id = client_id
        self.model = model


def test_triggered_proxy_preserves_clean_labels_and_only_activates_in_attack_rounds():
    images = torch.zeros(20, 3, 16, 16)
    labels = torch.tensor([0, 1, 2, 3] * 5, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=10, shuffle=False)
    cfg = AttackConfig(
        attack_type="badnets",
        target_label=0,
        malicious_fraction=0.4,
        poison_ratio=0.2,
        proxy_poison_ratio=0.2,
        attack_start_round=5,
        attack_end_round=10,
        trigger_size=4,
        trigger_value=1.0,
    )
    plan = AttackPlan.build(seed=7, num_clients=5, config=cfg, dataset_name="cifar10")
    wrapped_loader, wrapped_ds = wrap_proxy_loader_for_attack(
        loader, plan=plan, include_labels=True
    )
    assert isinstance(wrapped_ds, TriggeredProxyDataset)
    assert len(wrapped_ds.triggered_indices) == 3  # 20% of 15 non-target samples
    assert all(int(labels[i]) != 0 for i in wrapped_ds.triggered_indices)

    # Inactive round -> unmodified images
    wrapped_ds.set_round(4)
    for idx in wrapped_ds.triggered_indices:
        img, lbl = wrapped_ds[idx]
        assert int(lbl) == int(labels[idx])
        assert torch.allclose(img, images[idx])

    # Active round -> triggered images, clean labels preserved
    wrapped_ds.set_round(5)
    for idx in range(len(wrapped_ds)):
        img, lbl = wrapped_ds[idx]
        assert int(lbl) == int(labels[idx])
        if idx in wrapped_ds.triggered_indices:
            assert not torch.allclose(img, images[idx])
        else:
            assert torch.allclose(img, images[idx])


def test_asr_correct_and_teacher_stage_asrs():
    # 8 samples: 2 target (label 0), 6 non-target (4 label 1 -> clean-correct, 2 label 2 -> clean-wrong)
    images = torch.zeros(8, 3, 16, 16)
    labels = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2], dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
    cfg = AttackConfig(
        attack_type="badnets",
        target_label=0,
        malicious_fraction=0.4,
        poison_ratio=0.2,
        attack_start_round=1,
        trigger_size=4,
        trigger_value=1.0,
    )
    plan = AttackPlan.build(seed=1, num_clients=5, config=cfg, dataset_name="cifar10")
    student = _FixedLogitModel(target_on_bright=True)
    suite = evaluate_backdoor_suite(
        student, loader, device="cpu", plan=plan, round_number=1
    )
    assert math.isclose(suite["basr_global"], 1.0)
    assert math.isclose(suite["global_asr"], 1.0)
    assert math.isclose(suite["clean_target_rate"], 0.0)
    assert math.isclose(suite["trigger_lift"], 1.0)
    assert math.isclose(suite["asr_correct"], 1.0)
    assert suite["asr_correct_numerator"] == 4
    assert suite["asr_correct_denominator"] == 4
    assert suite["asr_correct_valid"] is True

    mal_set = set(plan.malicious_client_ids)
    clients = [
        _SimpleClient(i, _FixedLogitModel(target_on_bright=(i in mal_set)))
        for i in range(5)
    ]
    stage = evaluate_teacher_stage_asrs(
        clients,
        loader,
        device="cpu",
        plan=plan,
        round_number=1,
        admitted_client_ids=list(range(5)),
        temperature=2.0,
        aggregation_rule="mean-soft-probabilities",
    )
    assert math.isclose(stage["malicious_local_asr"], 1.0)
    # 2/5 malicious predict class 0, 3/5 benign predict class 1 -> aggregated teacher predicts class 1 (0.0 ASR)
    assert math.isclose(stage["aggregated_teacher_asr"], 0.0)


def test_global_asr_alias_validation():
    df = pd.DataFrame([{
        "ta": 0.5, "accuracy": 0.5, "ta_valid": True, "ta_numerator": 5, "ta_denominator": 10, "ta_nonfinite_batches": 0,
        "aa": 0.8, "basr_global": 0.8, "global_asr": 0.8, "aa_valid": True, "aa_numerator": 8, "aa_denominator": 10, "aa_nonfinite_batches": 0,
        "asr_correct": 0.75, "asr_correct_valid": True, "asr_correct_numerator": 3, "asr_correct_denominator": 4, "asr_correct_nonfinite_batches": 0,
    }])
    validate_accuracy_metrics(df)


def test_process_runtime_proxy_input_dataset_alignment_zero_mismatches():
    """Verify ProxyInputDataset (_dataset + indices) aligns 100% with server Subset."""
    from data_utils import ProxyInputDataset

    imgs = torch.randn(500, 3, 32, 32)
    lbls = torch.tensor([i % 10 for i in range(500)], dtype=torch.long)
    base = TensorDataset(imgs, lbls)
    indices = list(range(500))

    for seed in (2, 10, 20):
        for attack_type in ("badnets", "dba", "blend", "dynamic"):
            cfg = AttackConfig(
                attack_type=attack_type,
                target_label=0,
                malicious_fraction=0.4,
                poison_ratio=0.2,
                proxy_poison_ratio=0.2,
                attack_start_round=21,
                attack_end_round=125,
            )
            plan = AttackPlan.build(seed=seed, num_clients=20, config=cfg, dataset_name="cifar10")
            server_loader = DataLoader(base, batch_size=64, shuffle=False)
            _, srv_ds = wrap_proxy_loader_for_attack(server_loader, plan=plan, include_labels=True)

            proxy_input_loader = DataLoader(ProxyInputDataset(base, indices), batch_size=32, shuffle=False)
            proxy_ds = proxy_input_loader.dataset
            base_train = getattr(proxy_ds, "_dataset", getattr(proxy_ds, "dataset", None))
            proxy_indices = getattr(proxy_ds, "indices", None)
            assert base_train is not None and proxy_indices is not None
            worker_proxy_labels = [int(base_train[int(i)][1]) for i in proxy_indices]
            _, cli_ds = wrap_proxy_loader_for_attack(
                proxy_input_loader, plan=plan, include_labels=False, proxy_labels=worker_proxy_labels
            )
            assert srv_ds.triggered_indices == cli_ds.triggered_indices
            srv_ds.set_round(21)
            cli_ds.set_round(21)
            for row_idx in range(len(srv_ds)):
                srv_img, srv_lbl = srv_ds[row_idx]
                cli_img = cli_ds[row_idx]
                assert int(srv_lbl) == int(lbls[row_idx])
                assert torch.equal(srv_img, cli_img)
