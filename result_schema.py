from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd

from niabd import NIABD_ALGORITHM_VERSION
from vcaa import VCAA_ALGORITHM_VERSION, VCAA_SUPPORTED_ALGORITHM_VERSIONS
from vcaa_contribution import OPT_ALGORITHM_VERSION, OPT_ROUND_FIELDS


RESULT_SCHEMA_VERSION = "fedagg-results-v3"
EVALUATION_METRIC_POLICY_VERSION = "ta-aa-validity-v1"
AGGREGATION_ALGORITHM_VERSION = "aggregation-v1-probability-space"

# Only effect values/aliases are masked. Counts, reasons, and input files stay
# intact so partial evaluations remain auditable, not usable observations.
_ACCURACY_VALUE_GROUPS = (
    ("ta", ("ta", "accuracy")),
    ("aa", ("aa", "basr_global", "global_asr")),
    ("asr_correct", ("asr_correct",)),
    ("final_ta", ("final_ta", "final_accuracy")),
    ("final_aa", ("final_aa", "final_basr_global", "final_global_asr")),
    ("final_asr_correct", ("final_asr_correct",)),
    ("best_ta", ("best_ta", "best_accuracy")),
)


def _validity_claim(value) -> Optional[bool]:
    if value is None or pd.isna(value):
        return None
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _invalid_accuracy_record(row: Mapping, stem: str, columns: Sequence[str]) -> bool:
    claim = _validity_claim(row.get(f"{stem}_valid"))
    if claim is False:
        return True
    counter = row.get(f"{stem}_nonfinite_batches")
    if counter is not None and not pd.isna(counter):
        if not math.isfinite(float(counter)) or float(counter) != 0.0:
            return True
    reason = row.get(f"{stem}_invalid_reason")
    if reason is not None and not pd.isna(reason) and str(reason).strip():
        return True
    for column in columns:
        if column not in row:
            continue
        value = row[column]
        if value is None or pd.isna(value):
            if claim is True:
                return True
        else:
            try:
                if not math.isfinite(float(value)):
                    return True
            except (TypeError, ValueError):
                return True
    return False


def mask_invalid_accuracy_record(row: Mapping) -> dict:
    """Fail closed on known invalid metrics, retaining legacy unknown status."""
    result = dict(row)
    for stem, columns in _ACCURACY_VALUE_GROUPS:
        if _invalid_accuracy_record(row, stem, columns):
            for column in columns:
                if column in result:
                    result[column] = float("nan")
    return result


def mask_invalid_accuracy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a masked copy; never overwrite historical source records."""
    result = frame.copy()
    if not any(column in frame.columns for _, columns in _ACCURACY_VALUE_GROUPS for column in columns):
        return result
    records = [mask_invalid_accuracy_record(row) for row in frame.to_dict("records")]
    for _, columns in _ACCURACY_VALUE_GROUPS:
        for column in columns:
            if column in result.columns:
                result[column] = [row[column] for row in records]
    return result


def validate_accuracy_metrics(frame: pd.DataFrame) -> None:
    """Reject a finite invalid metric, including legacy alias escape routes."""
    for row in frame.to_dict("records"):
        masked = mask_invalid_accuracy_record(row)
        for stem, columns in _ACCURACY_VALUE_GROUPS:
            for column in columns:
                if column in row and pd.notna(row[column]) and pd.isna(masked[column]):
                    raise ValueError(f"invalid {stem.upper()} must have a missing value: {column}")
            present = [column for column in columns if column in row]
            if len(present) >= 2:
                left = row[present[0]]
                for other_col in present[1:]:
                    right = row[other_col]
                    if pd.isna(left) != pd.isna(right) or (
                        pd.notna(left)
                        and not math.isclose(
                            float(left), float(right), rel_tol=0.0, abs_tol=1e-8
                        )
                    ):
                        raise ValueError(f"{stem.upper()} aliases diverge.")
            if _validity_claim(row.get(f"{stem}_valid")) is True:
                if _invalid_accuracy_record(row, stem, columns):
                    raise ValueError(f"{stem.upper()} validity contradicts its evaluation evidence.")
                denominator = row.get(f"{stem}_denominator")
                if denominator is not None and (pd.isna(denominator) or float(denominator) <= 0):
                    raise ValueError(f"valid {stem.upper()} requires a positive denominator.")

VCAA_V5_ROUND_COLUMNS = frozenset({
    "vcaa_freshness_valid_teachers",
    "vcaa_effective_teacher_count",
    "vcaa_weight_cv",
    "vcaa_weight_total_variation_from_uniform",
    "vcaa_content_reliability_saturation_fraction",
    "vcaa_content_score_center",
    "vcaa_content_score_scale",
    "vcaa_content_threshold_role",
    "vcaa_threshold_used_for_weighting",
    "vcaa_version_lag_score_mean",
    "vcaa_age_score_mean",
    "vcaa_content_gate_active",
    "vcaa_content_threshold_source",
    "vcaa_content_history_observations",
    "vcaa_content_valid",
    "vcaa_content_rejected",
    "vcaa_effective_age_half_life_s",
    "vcaa_effective_max_knowledge_age_s",
    "vcaa_age_scale_mode",
})

VCAA_V5_ADMISSION_COLUMNS = frozenset({
    "admitted",
    "hard_valid",
    "version_lag",
    "knowledge_age_s",
    "generated_at_s",
    "received_at_s",
    "consumed_at_s",
    "content_score_center",
    "content_score_scale",
    "content_score_z",
    "normalized_aggregation_weight",
    "effective_weight_ratio_to_uniform",
    "weighting_mode",
    "vcaa_threshold_used_for_weighting",
    "vcaa_final_score_used_for_weighting",
    "version_lag_score",
    "age_score",
    "raw_version_lag",
    "timestamp_valid",
    "content_threshold",
    "content_valid",
    "content_gate_active",
    "content_rejection_reason",
    "rejection_reason",
    "content_threshold_source",
    "content_history_observations",
    "effective_age_half_life_s",
    "effective_max_knowledge_age_s",
    "age_scale_mode",
    "content_reliability",
    "aggregation_weight",
})

VCAA_V5_RUNTIME_COLUMNS = frozenset({
    "vcaa_hard_valid",
    "vcaa_absolute_version_valid",
    "vcaa_age_valid",
    "vcaa_freshness_score",
    "vcaa_threshold",
    "vcaa_content_score_center",
    "vcaa_content_score_scale",
    "vcaa_content_score_z",
    "vcaa_normalized_aggregation_weight",
    "vcaa_effective_weight_ratio_to_uniform",
    "vcaa_weighting_mode",
    "vcaa_threshold_used_for_weighting",
    "vcaa_final_score_used_for_weighting",
    "vcaa_version_lag_score",
    "vcaa_age_score",
    "vcaa_timestamp_valid",
    "vcaa_content_valid",
    "vcaa_content_gate_active",
    "vcaa_content_rejection_reason",
    "vcaa_rejection_reason",
    "vcaa_effective_age_half_life_s",
    "vcaa_effective_max_knowledge_age_s",
    "vcaa_age_scale_mode",
    "vcaa_content_reliability",
    "vcaa_aggregation_weight",
})

# Compatibility aliases keep downstream scripts import-stable while the
# algorithm lineage and validation semantics move to v5.
VCAA_V4_ROUND_COLUMNS = VCAA_V5_ROUND_COLUMNS
VCAA_V4_ADMISSION_COLUMNS = VCAA_V5_ADMISSION_COLUMNS
VCAA_V4_RUNTIME_COLUMNS = VCAA_V5_RUNTIME_COLUMNS


@dataclass(frozen=True)
class MetricSchemaEntry:
    name: str
    type: str
    nullable: bool
    applicable_methods: tuple[str, ...]
    applicable_runtimes: tuple[str, ...]
    missing_value: object
    description: str
    unit: str = ""


SCHEMA_ENTRIES: tuple[MetricSchemaEntry, ...] = (
    MetricSchemaEntry("run_uid", "string", False, ("*",), ("*",), "", "Stable run identity."),
    MetricSchemaEntry("result_schema_version", "string", False, ("*",), ("*",), RESULT_SCHEMA_VERSION, "Typed result schema lineage."),
    MetricSchemaEntry("vcaa_algorithm_version", "string", False, ("*",), ("*",), "none", "VCAA implementation lineage."),
    MetricSchemaEntry("niabd_algorithm_version", "string", False, ("*",), ("*",), "none", "NIABD implementation lineage."),
    MetricSchemaEntry("aggregation_algorithm_version", "string", False, ("*",), ("*",), AGGREGATION_ALGORITHM_VERSION, "Probability-space aggregation lineage."),
    MetricSchemaEntry("run_class", "string", False, ("*",), ("*",), "", "formal, smoke, synthetic, or control."),
    MetricSchemaEntry("attack_condition", "string", False, ("*",), ("*",), "none", "clean, attacked, or triggered-no-poison."),
    MetricSchemaEntry("ta", "number", True, ("*",), ("*",), None, "Clean test accuracy (TA)."),
    MetricSchemaEntry("ta_numerator", "integer", False, ("*",), ("*",), 0, "Correct clean test predictions."),
    MetricSchemaEntry("ta_denominator", "integer", False, ("*",), ("*",), 0, "Valid clean test labels evaluated."),
    MetricSchemaEntry("ta_valid", "boolean", False, ("*",), ("*",), False, "Whether TA has a complete finite evaluation."),
    MetricSchemaEntry("ta_nonfinite_batches", "integer", False, ("*",), ("*",), 0, "Clean evaluation batches with non-finite logits."),
    MetricSchemaEntry("ta_invalid_reason", "string", True, ("*",), ("*",), None, "Reason TA is invalid."),
    MetricSchemaEntry("ta_test_dataset_identity", "string", True, ("*",), ("*",), None, "Identity of the clean test split."),
    MetricSchemaEntry("aa", "number", True, ("*",), ("*",), None, "Triggered attack accuracy (AA); not applicable for clean runs."),
    MetricSchemaEntry("aa_numerator", "integer", False, ("*",), ("*",), 0, "Triggered predictions equal to the target label."),
    MetricSchemaEntry("aa_denominator", "integer", False, ("*",), ("*",), 0, "Non-target test samples used for AA."),
    MetricSchemaEntry("aa_valid", "boolean", False, ("*",), ("*",), False, "Whether AA has a complete finite evaluation."),
    MetricSchemaEntry("aa_nonfinite_batches", "integer", False, ("*",), ("*",), 0, "Triggered evaluation batches with non-finite logits."),
    MetricSchemaEntry("aa_invalid_reason", "string", True, ("*",), ("*",), None, "Reason AA is invalid or not applicable."),
    MetricSchemaEntry("clean_target_rate", "number", True, ("*",), ("*",), None, "Target predictions on non-target clean test images, without a trigger."),
    MetricSchemaEntry("clean_target_numerator", "integer", True, ("*",), ("*",), None, "Clean non-target images predicted as the attack target."),
    MetricSchemaEntry("clean_target_denominator", "integer", True, ("*",), ("*",), None, "Non-target clean images evaluated for target prediction."),
    MetricSchemaEntry("clean_target_valid", "boolean", True, ("*",), ("*",), None, "Whether the clean target prediction diagnostic is complete and finite."),
    MetricSchemaEntry("trigger_lift", "number", True, ("*",), ("*",), None, "AA minus clean target prediction rate on the same non-target test population."),
    MetricSchemaEntry("global_asr", "number", True, ("*",), ("*",), None, "Server student final attack success rate (alias of AA)."),
    MetricSchemaEntry("malicious_local_asr", "number", True, ("*",), ("*",), None, "Mean triggered ASR across malicious clients' local models."),
    MetricSchemaEntry("aggregated_teacher_asr", "number", True, ("*",), ("*",), None, "Triggered ASR of the aggregated teacher soft-probability ensemble."),
    MetricSchemaEntry("student_asr_before_kd", "number", True, ("*",), ("*",), None, "Server student triggered ASR immediately before server KD."),
    MetricSchemaEntry("student_asr_after_kd", "number", True, ("*",), ("*",), None, "Server student triggered ASR immediately after server KD."),
    MetricSchemaEntry("asr_correct", "number", True, ("*",), ("*",), None, "Triggered ASR restricted to originally correctly classified non-target test samples."),
    MetricSchemaEntry("asr_correct_numerator", "integer", True, ("*",), ("*",), None, "Clean-correct non-target images predicted as target when triggered."),
    MetricSchemaEntry("asr_correct_denominator", "integer", True, ("*",), ("*",), None, "Clean-correct non-target images evaluated for ASR_correct."),
    MetricSchemaEntry("asr_correct_valid", "boolean", True, ("*",), ("*",), None, "Whether ASR_correct evaluation is complete and finite."),
    MetricSchemaEntry("asr_correct_nonfinite_batches", "integer", True, ("*",), ("*",), None, "Paired evaluation batches with non-finite logits."),
    MetricSchemaEntry("asr_correct_invalid_reason", "string", True, ("*",), ("*",), None, "Reason ASR_correct is invalid or not applicable."),
    MetricSchemaEntry("final_global_asr", "number", True, ("*",), ("*",), None, "Final Global ASR summary alias."),
    MetricSchemaEntry("final_malicious_local_asr", "number", True, ("*",), ("*",), None, "Final round Malicious Local ASR."),
    MetricSchemaEntry("final_aggregated_teacher_asr", "number", True, ("*",), ("*",), None, "Final round Aggregated Teacher ASR."),
    MetricSchemaEntry("final_student_asr_before_kd", "number", True, ("*",), ("*",), None, "Final round Student ASR before KD."),
    MetricSchemaEntry("final_student_asr_after_kd", "number", True, ("*",), ("*",), None, "Final round Student ASR after KD."),
    MetricSchemaEntry("final_asr_correct", "number", True, ("*",), ("*",), None, "Final round ASR_correct."),
    MetricSchemaEntry("final_asr_correct_numerator", "integer", True, ("*",), ("*",), None, "Final ASR_correct numerator."),
    MetricSchemaEntry("final_asr_correct_denominator", "integer", True, ("*",), ("*",), None, "Final ASR_correct denominator."),
    MetricSchemaEntry("final_asr_correct_valid", "boolean", True, ("*",), ("*",), None, "Final ASR_correct validity."),
    MetricSchemaEntry("final_asr_correct_nonfinite_batches", "integer", True, ("*",), ("*",), None, "Final ASR_correct nonfinite batches."),
    MetricSchemaEntry("final_asr_correct_invalid_reason", "string", True, ("*",), ("*",), None, "Final ASR_correct invalid reason."),
    MetricSchemaEntry("aa_target_label", "integer", True, ("*",), ("*",), None, "AA target class."),
    MetricSchemaEntry("aa_trigger_type", "string", True, ("*",), ("*",), None, "AA trigger construction."),
    MetricSchemaEntry("aa_trigger_size", "integer", True, ("*",), ("*",), None, "AA trigger size when applicable."),
    MetricSchemaEntry("aa_trigger_value", "number", True, ("*",), ("*",), None, "AA trigger value when applicable."),
    MetricSchemaEntry("aa_evaluation_round", "integer", True, ("*",), ("*",), None, "Round at which AA was evaluated."),
    MetricSchemaEntry("final_ta", "number", True, ("*",), ("*",), None, "Final TA summary alias."),
    MetricSchemaEntry("final_aa", "number", True, ("*",), ("*",), None, "Final AA summary alias."),
    MetricSchemaEntry("evaluation_metric_policy_version", "string", True, ("*",), ("*",), None, "Append-only TA/AA validity policy; legacy absence is unknown."),
    MetricSchemaEntry("final_ta_valid", "boolean", True, ("*",), ("*",), None, "Validity of the actual final-round TA, not the last valid round."),
    MetricSchemaEntry("final_aa_valid", "boolean", True, ("*",), ("*",), None, "Validity of the actual final-round AA."),
    MetricSchemaEntry("final_ta_numerator", "integer", True, ("*",), ("*",), None, "Final TA diagnostic numerator."),
    MetricSchemaEntry("final_ta_denominator", "integer", True, ("*",), ("*",), None, "Final TA diagnostic denominator."),
    MetricSchemaEntry("final_aa_numerator", "integer", True, ("*",), ("*",), None, "Final AA diagnostic numerator."),
    MetricSchemaEntry("final_aa_denominator", "integer", True, ("*",), ("*",), None, "Final AA diagnostic denominator."),
    MetricSchemaEntry("final_ta_nonfinite_batches", "integer", True, ("*",), ("*",), None, "Final TA non-finite batch count."),
    MetricSchemaEntry("final_aa_nonfinite_batches", "integer", True, ("*",), ("*",), None, "Final AA non-finite batch count."),
    MetricSchemaEntry("final_ta_invalid_reason", "string", True, ("*",), ("*",), None, "Final TA invalidity reason."),
    MetricSchemaEntry("final_aa_invalid_reason", "string", True, ("*",), ("*",), None, "Final AA invalidity or non-applicability reason."),
    MetricSchemaEntry("ta_valid_rounds", "integer", True, ("*",), ("*",), None, "Rounds with reportable TA."),
    MetricSchemaEntry("aa_valid_rounds", "integer", True, ("*",), ("*",), None, "Rounds with reportable AA."),
    MetricSchemaEntry("transaction_id", "string", False, ("*",), ("*",), "", "Round transaction identity."),
    MetricSchemaEntry("transaction_status", "string", False, ("*",), ("*",), "committed", "prepare/commit/abort status."),
    MetricSchemaEntry("student_snapshot_sha256", "string", True, ("*",), ("*",), None, "Pre-update student proxy logits identity."),
    MetricSchemaEntry("received_teachers", "integer", False, ("*",), ("*",), 0, "Accepted packet count before VCAA."),
    MetricSchemaEntry("admitted_teachers", "integer", False, ("*",), ("*",), 0, "VCAA admitted teacher count."),
    MetricSchemaEntry("memory_candidate_teachers", "integer", True, ("niabd", "vcaa-niabd"), ("*",), None, "NIABD candidate count."),
    MetricSchemaEntry("normal_eligible_teachers", "integer", True, ("niabd", "vcaa-niabd"), ("*",), None, "Normal memory-eligible count."),
    MetricSchemaEntry("drift_recovery_candidates", "integer", True, ("niabd", "vcaa-niabd"), ("*",), None, "Consensus drift recovery count."),
    MetricSchemaEntry("memory_update_teachers", "integer", True, ("niabd", "vcaa-niabd"), ("*",), None, "Raw teachers used for memory update."),
    MetricSchemaEntry("teachers_purified", "integer", False, ("*",), ("*",), 0, "Teacher packets passed through purification."),
    MetricSchemaEntry("niabd_defense_available", "boolean", True, ("niabd", "vcaa-niabd"), ("*",), None, "Whether trusted memory exists."),
    MetricSchemaEntry("niabd_purification_applied", "boolean", True, ("niabd", "vcaa-niabd"), ("*",), None, "Whether purification was executed."),
    MetricSchemaEntry("niabd_memory_updated", "boolean", True, ("niabd", "vcaa-niabd"), ("*",), None, "Whether memory changed this round."),
    MetricSchemaEntry("niabd_memory_update_reason", "string", True, ("niabd", "vcaa-niabd"), ("*",), None, "Explicit NIABD state-machine reason."),
    MetricSchemaEntry("niabd_observations", "number", True, ("niabd", "vcaa-niabd"), ("*",), None, "Cumulative eligible teacher-proxy observations."),
    MetricSchemaEntry("vcaa_history_size", "integer", True, ("vcaa", "vcaa-niabd"), ("*",), None, "VCAA history size."),
    MetricSchemaEntry("vcaa_version_lag_score_mean", "number", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Mean eligible version-lag decay score."),
    MetricSchemaEntry("vcaa_age_score_mean", "number", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Mean wall-clock age decay score."),
    MetricSchemaEntry("vcaa_content_gate_active", "boolean", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Whether historical content admission was active."),
    MetricSchemaEntry("vcaa_content_threshold_source", "string", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Content threshold calibration source or inactive reason."),
    MetricSchemaEntry("vcaa_content_history_observations", "integer", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Historical content observations used for calibration."),
    MetricSchemaEntry("vcaa_content_valid", "integer", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Hard-valid teachers passing content admission."),
    MetricSchemaEntry("vcaa_content_rejected", "integer", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Hard-valid teachers rejected by content admission."),
    MetricSchemaEntry("vcaa_effective_age_half_life_s", "number", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Effective VCAA age half-life in seconds."),
    MetricSchemaEntry("vcaa_effective_max_knowledge_age_s", "number", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Effective VCAA maximum knowledge age in seconds."),
    MetricSchemaEntry("vcaa_age_scale_mode", "string", True, ("vcaa", "vcaa-niabd"), ("*",), None, "Fixed or bounded runtime-calibrated age scale."),
    MetricSchemaEntry("numeric_failure_count", "integer", False, ("*",), ("*",), 0, "Actual numeric failures."),
    MetricSchemaEntry("local_amp_overflow_count", "integer", True, ("*",), ("process-semi-async",), None, "Recoverable Client local-training AMP overflows."),
    MetricSchemaEntry("distillation_amp_overflow_count", "integer", True, ("*",), ("process-semi-async",), None, "Recoverable Client reverse-distillation AMP overflows."),
    MetricSchemaEntry("optimizer_step_skipped_count", "integer", True, ("*",), ("process-semi-async",), None, "Optimizer steps safely skipped by AMP overflow handling."),
    MetricSchemaEntry("local_optimizer_step_count", "integer", True, ("*",), ("process-semi-async",), None, "Successful Client local optimizer steps."),
    MetricSchemaEntry("distillation_optimizer_step_count", "integer", True, ("*",), ("process-semi-async",), None, "Successful Client reverse-distillation optimizer steps."),
    MetricSchemaEntry("rollback_reason", "string", True, ("*",), ("*",), None, "Round/run rollback reason."),
    MetricSchemaEntry("checkpoint_path", "string", True, ("*",), ("*",), None, "Committed checkpoint path."),
    MetricSchemaEntry("checkpoint_sha256", "string", True, ("*",), ("*",), None, "Committed checkpoint hash."),
    MetricSchemaEntry("git_commit_sha", "string", True, ("*",), ("*",), None, "Git commit used for the run."),
    MetricSchemaEntry("git_dirty", "boolean", True, ("*",), ("*",), None, "Whether the source tree was dirty."),
    MetricSchemaEntry("config_sha256", "string", True, ("*",), ("*",), None, "Run configuration/manifest hash."),
    MetricSchemaEntry("runtime_profile_sha256", "string", True, ("*",), ("*",), None, "Runtime profile hash when applicable."),
)

OPTIONAL_BACKWARD_COMPAT_COLUMNS = frozenset({
    "git_commit_sha",
    "git_dirty",
    "config_sha256",
    "runtime_profile_sha256",
    "vcaa_version_lag_score_mean",
    "vcaa_age_score_mean",
    "vcaa_content_gate_active",
    "vcaa_content_threshold_source",
    "vcaa_content_history_observations",
    "vcaa_content_valid",
    "vcaa_content_rejected",
    "vcaa_effective_age_half_life_s",
    "vcaa_effective_max_knowledge_age_s",
    "vcaa_age_scale_mode",
    "local_amp_overflow_count",
    "distillation_amp_overflow_count",
    "optimizer_step_skipped_count",
    "local_optimizer_step_count",
    "distillation_optimizer_step_count",
    "ta",
    "ta_numerator",
    "ta_denominator",
    "ta_valid",
    "ta_nonfinite_batches",
    "ta_test_dataset_identity",
    "aa",
    "aa_numerator",
    "aa_denominator",
    "aa_valid",
    "aa_nonfinite_batches",
    "aa_invalid_reason",
    "clean_target_rate",
    "clean_target_numerator",
    "clean_target_denominator",
    "clean_target_valid",
    "trigger_lift",
    "global_asr",
    "malicious_local_asr",
    "aggregated_teacher_asr",
    "student_asr_before_kd",
    "student_asr_after_kd",
    "asr_correct",
    "asr_correct_numerator",
    "asr_correct_denominator",
    "asr_correct_valid",
    "asr_correct_nonfinite_batches",
    "asr_correct_invalid_reason",
    "final_global_asr",
    "final_malicious_local_asr",
    "final_aggregated_teacher_asr",
    "final_student_asr_before_kd",
    "final_student_asr_after_kd",
    "final_asr_correct",
    "final_asr_correct_numerator",
    "final_asr_correct_denominator",
    "final_asr_correct_valid",
    "final_asr_correct_nonfinite_batches",
    "final_asr_correct_invalid_reason",
    "aa_target_label",
    "aa_trigger_type",
    "aa_trigger_size",
    "aa_trigger_value",
    "aa_evaluation_round",
    "final_ta",
    "final_aa",
    "ta_invalid_reason",
    "evaluation_metric_policy_version",
    "final_ta_valid",
    "final_aa_valid",
    "final_ta_numerator",
    "final_ta_denominator",
    "final_aa_numerator",
    "final_aa_denominator",
    "final_ta_nonfinite_batches",
    "final_aa_nonfinite_batches",
    "final_ta_invalid_reason",
    "final_aa_invalid_reason",
    "ta_valid_rounds",
    "aa_valid_rounds",
})


def schema_dict() -> dict:
    return {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "evaluation_metric_policy_version": EVALUATION_METRIC_POLICY_VERSION,
        "entries": [asdict(entry) for entry in SCHEMA_ENTRIES],
        "optional_vcaa_contribution_round_fields": list(OPT_ROUND_FIELDS),
    }


def schema_hash() -> str:
    payload = json.dumps(schema_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def algorithm_versions(*, vcaa_enabled: bool, niabd_enabled: bool) -> dict[str, str]:
    return {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "vcaa_algorithm_version": VCAA_ALGORITHM_VERSION if vcaa_enabled else "none",
        "niabd_algorithm_version": NIABD_ALGORITHM_VERSION if niabd_enabled else "none",
        "aggregation_algorithm_version": AGGREGATION_ALGORITHM_VERSION,
    }


def required_columns() -> set[str]:
    # These fields are appended by new runs but are absent from immutable v3
    # baseline CSVs.  Old frames remain valid and merge with NaN/empty values.
    return {
        entry.name
        for entry in SCHEMA_ENTRIES
        if entry.name not in OPTIONAL_BACKWARD_COMPAT_COLUMNS
    }


def validate_frame(
    frame: pd.DataFrame,
    *,
    method: Optional[str] = None,
    runtime: Optional[str] = None,
    require_rounds: bool = False,
) -> None:
    missing = sorted(required_columns() - set(frame.columns))
    if missing:
        raise ValueError(f"result schema {RESULT_SCHEMA_VERSION} missing columns: {missing}")
    if frame.empty:
        raise ValueError("result schema rejects an empty result frame.")
    if frame["run_uid"].isna().any() or (frame["run_uid"].astype(str).str.strip() == "").any():
        raise ValueError("run_uid must be non-empty for every result row.")
    validate_accuracy_metrics(frame)
    if "ta" in frame.columns and "accuracy" in frame.columns:
        left = pd.to_numeric(frame["ta"], errors="coerce")
        right = pd.to_numeric(frame["accuracy"], errors="coerce")
        comparable = left.notna() & right.notna()
        if comparable.any() and not left[comparable].equals(right[comparable]):
            if not (left[comparable] - right[comparable]).abs().le(1e-8).all():
                raise ValueError("TA and accuracy aliases diverge.")
    if "aa" in frame.columns and "basr_global" in frame.columns:
        left = pd.to_numeric(frame["aa"], errors="coerce")
        right = pd.to_numeric(frame["basr_global"], errors="coerce")
        comparable = left.notna() & right.notna()
        if comparable.any() and not (left[comparable] - right[comparable]).abs().le(1e-8).all():
            raise ValueError("AA and basr_global aliases diverge.")
    for numerator, denominator in (
        ("ta_numerator", "ta_denominator"),
        ("aa_numerator", "aa_denominator"),
        ("asr_correct_numerator", "asr_correct_denominator"),
    ):
        if numerator in frame.columns and denominator in frame.columns:
            num = pd.to_numeric(frame[numerator], errors="coerce")
            den = pd.to_numeric(frame[denominator], errors="coerce")
            if (num < 0).any() or (den < 0).any() or (num > den).any():
                raise ValueError(f"{numerator} must lie in [0, {denominator}].")
    for column in ("result_schema_version", "vcaa_algorithm_version", "niabd_algorithm_version", "aggregation_algorithm_version"):
        if column not in frame.columns:
            raise ValueError(f"missing algorithm lineage column: {column}")
    if set(frame["result_schema_version"].astype(str)) != {RESULT_SCHEMA_VERSION}:
        raise ValueError("mixed or invalid result_schema_version.")
    for column in (
        "vcaa_algorithm_version",
        "niabd_algorithm_version",
        "aggregation_algorithm_version",
    ):
        values = frame[column].astype(str).str.strip()
        if values.eq("").any() or values.eq("nan").any():
            raise ValueError(f"{column} cannot be empty or NaN.")
    if "transaction_status" in frame.columns:
        statuses = set(frame["transaction_status"].dropna().astype(str))
        if not statuses.issubset({"committed", "aborted"}):
            raise ValueError("invalid transaction_status in result rows.")
    for column in (
        "received_teachers",
        "admitted_teachers",
        "memory_candidate_teachers",
        "normal_eligible_teachers",
        "drift_recovery_candidates",
        "memory_update_teachers",
        "vcaa_history_size",
        "local_amp_overflow_count",
        "distillation_amp_overflow_count",
        "optimizer_step_skipped_count",
        "local_optimizer_step_count",
        "distillation_optimizer_step_count",
    ):
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if (values < 0).any() or (~(values % 1 == 0)).any():
            raise ValueError(f"{column} must contain non-negative integers.")
    for column in ("checkpoint_sha256", "student_snapshot_sha256"):
        if column in frame.columns:
            values = frame[column].dropna().astype(str)
            if any(value and len(value) != 64 for value in values):
                raise ValueError(f"{column} contains an invalid SHA-256 value.")
    vcaa_v5_rows = frame[
        frame["vcaa_algorithm_version"].astype(str).isin(VCAA_SUPPORTED_ALGORITHM_VERSIONS)
    ]
    # The v5 diagnostics below are round-level fields.  Summary rows carry
    # the same algorithm lineage but intentionally retain their compact,
    # historical summary schema.
    if not vcaa_v5_rows.empty and "round" in frame.columns:
        missing_v5 = sorted(VCAA_V5_ROUND_COLUMNS - set(frame.columns))
        if missing_v5:
            raise ValueError(
                "VCAA v5 round result is missing columns: "
                f"{missing_v5}"
            )
        valid_counts = pd.to_numeric(
            vcaa_v5_rows["vcaa_freshness_valid_teachers"],
            errors="coerce",
        )
        if valid_counts.isna().any() or (valid_counts < 0).any():
            raise ValueError("VCAA v5 admitted teacher counts are invalid.")
        admitted_counts = pd.to_numeric(
            vcaa_v5_rows["admitted_teachers"], errors="coerce"
        )
        ess = pd.to_numeric(
            vcaa_v5_rows["vcaa_effective_teacher_count"], errors="coerce"
        )
        cv = pd.to_numeric(vcaa_v5_rows["vcaa_weight_cv"], errors="coerce")
        tv = pd.to_numeric(
            vcaa_v5_rows["vcaa_weight_total_variation_from_uniform"],
            errors="coerce",
        )
        saturation = pd.to_numeric(
            vcaa_v5_rows["vcaa_content_reliability_saturation_fraction"],
            errors="coerce",
        )
        observed = admitted_counts > 0
        for name, values in (
            ("ESS", ess),
            ("weight CV", cv),
            ("weight TV", tv),
            ("saturation", saturation),
        ):
            observed_values = values[observed]
            if observed_values.isna().any() or not observed_values.map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(
                    f"VCAA v5 {name} diagnostics must be finite."
                )
        if (ess[observed] < 1.0).any():
            raise ValueError("VCAA v5 ESS must be at least one.")
        if (ess[observed] > admitted_counts[observed] + 1e-5).any():
            raise ValueError("VCAA v5 ESS exceeds admitted teacher count.")
        if (cv[observed] < 0.0).any() or (tv[observed] < 0.0).any():
            raise ValueError("VCAA v5 weight dispersion diagnostics are negative.")
        if (saturation[observed] < 0.0).any() or (saturation[observed] > 1.0).any():
            raise ValueError("VCAA v5 saturation fraction is outside [0, 1].")
    optimized = frame[frame["vcaa_algorithm_version"].astype(str) == OPT_ALGORITHM_VERSION]
    if not optimized.empty and "round" in frame.columns:
        missing = sorted(set(OPT_ROUND_FIELDS) - set(optimized.columns))
        if missing:
            raise ValueError(f"Optimized VCAA diagnostics missing: {missing}")
        for _, row in optimized.iterrows():
            mode = str(row["vcaa_opt_mode"])
            status = str(row["vcaa_opt_status"])
            if mode not in {"opt", "opt-budget"} or status not in {"converged", "empty_action_set", "empty_candidate_set"}:
                raise ValueError("Optimized VCAA mode/status invalid.")
            if status != "converged":
                if int(row["admitted_teachers"]) != 0:
                    raise ValueError("Empty VCAA optimization has admitted teachers.")
                continue
            for name in ("vcaa_opt_gap", "vcaa_opt_objective", "vcaa_opt_initial_objective", "vcaa_opt_weighted_lag", "vcaa_opt_stale_mass", "vcaa_opt_budget_violation"):
                if not math.isfinite(float(row[name])):
                    raise ValueError(f"Nonfinite optimized VCAA field: {name}")
            if float(row["vcaa_opt_gap"]) < 0 or float(row["vcaa_opt_objective"]) > float(row["vcaa_opt_initial_objective"]) + 1e-8:
                raise ValueError("VCAA optimization certificate invalid.")
            if not -1e-8 <= float(row["vcaa_opt_stale_mass"]) <= 1 + 1e-8:
                raise ValueError("VCAA stale contribution mass outside [0,1].")
            if mode == "opt-budget":
                budget = float(row["vcaa_opt_budget_effective"])
                if not math.isfinite(budget) or float(row["vcaa_opt_weighted_lag"]) > budget + 1e-8 or float(row["vcaa_opt_budget_violation"]) > 1e-8:
                    raise ValueError("VCAA lag budget violated.")
    if method is not None:
        method = str(method).lower()
        expected_vcaa = set(VCAA_SUPPORTED_ALGORITHM_VERSIONS) if method in {"vcaa", "vcaa-niabd"} else {"none"}
        expected_niabd = NIABD_ALGORITHM_VERSION if method in {"niabd", "vcaa-niabd"} else "none"
        observed_vcaa = set(frame["vcaa_algorithm_version"].astype(str))
        if len(observed_vcaa) != 1 or not observed_vcaa.issubset(expected_vcaa):
            raise ValueError("VCAA algorithm lineage does not match method.")
        if set(frame["niabd_algorithm_version"].astype(str)) != {expected_niabd}:
            raise ValueError("NIABD algorithm lineage does not match method.")
    if runtime is not None and "runtime" in frame.columns:
        if set(frame["runtime"].astype(str)) != {str(runtime)}:
            raise ValueError("result runtime lineage does not match expected runtime.")
    if require_rounds and "round" in frame.columns:
        grouped = frame.groupby("run_uid", dropna=False)
        for run_uid, group in grouped:
            rounds = pd.to_numeric(group["round"], errors="coerce").dropna().astype(int).sort_values().tolist()
            if rounds != list(range(1, len(rounds) + 1)):
                raise ValueError(f"rounds are missing or duplicated for run_uid={run_uid}.")


def write_schema(path: str | Path) -> None:
    Path(path).write_text(json.dumps(schema_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
