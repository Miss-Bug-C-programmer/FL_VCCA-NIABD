"""Regression tests for post-warmup NIABD with a small reference cohort."""

import pytest
import torch

from admission import TeacherKnowledge, TeacherMetadata
from niabd import NIABDConfig, NeuroInspiredAdaptiveBackdoorDefense


@pytest.mark.parametrize("enforce_absolute_distance", [False, True])
def test_missing_anchor_rank_returns_an_empty_mask(enforce_absolute_distance):
    controller = NeuroInspiredAdaptiveBackdoorDefense()
    student = torch.tensor([[3.0, 0.0, -1.0], [0.0, 3.0, -1.0]])
    required = controller._required_consensus_teachers(1)
    assert required == 2
    mask = controller._student_anchored_candidates(
        student.unsqueeze(0), student, required,
        enforce_absolute_distance=enforce_absolute_distance,
    )
    assert torch.equal(mask, torch.tensor([False]))
    # A cohort that exactly meets the requested rank remains selectable.
    mask = controller._student_anchored_candidates(
        student.repeat(2, 1, 1), student, required,
        enforce_absolute_distance=enforce_absolute_distance,
    )
    assert torch.equal(mask, torch.tensor([True, True]))


def test_single_reference_after_warmup_keeps_memory_and_returns_action():
    controller = NeuroInspiredAdaptiveBackdoorDefense(NIABDConfig(warmup_rounds=1))
    labels = torch.tensor([0, 1])
    student = torch.tensor([[3.0, 0.0, -1.0], [0.0, 3.0, -1.0]])

    def run_round(number, count):
        teachers = [
            TeacherKnowledge(
                metadata=TeacherMetadata(
                    client_id=i, model_round=number, generated_at_s=float(number)
                ),
                logits=student.clone(),
            )
            for i in range(count)
        ]
        return controller.purify(
            teacher_knowledge=teachers[:1],
            reference_knowledge=teachers,
            student_logits=student,
            proxy_labels=labels,
            current_round=number,
        )

    run_round(1, 4)
    before = controller.snapshot_state()
    assert before["trusted_mean"] is not None
    result = run_round(2, 1)
    assert result.metrics["warmup"] == 0.0
    assert result.metrics["niabd_reference_teachers"] == 1
    assert result.metrics["niabd_student_supports_drift"] is False
    assert result.metrics["niabd_trusted_memory_updated"] is False
    assert [t.metadata.client_id for t in result.purified_knowledge] == [0]
    assert torch.isfinite(result.purified_knowledge[0].logits).all()
    after = controller.snapshot_state()
    for key in ("trusted_mean", "trusted_variance", "thresholds"):
        assert torch.equal(before[key], after[key])
    # One admitted teacher can still have a full reference cohort.
    resumed = run_round(3, 4)
    assert resumed.metrics["niabd_reference_teachers"] == 4
    assert resumed.metrics["niabd_action_teachers"] == 1
    assert resumed.metrics["niabd_trusted_memory_updated"] is True
