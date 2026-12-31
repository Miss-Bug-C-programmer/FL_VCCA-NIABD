from __future__ import annotations

import json
from checkpointing import capture_rng_state, restore_rng_state
from trainer import TrainingPolicy, ProxyKDBatches, scaler_state_dict, restore_scaler_state

import copy
from dataclasses import dataclass
import math
import multiprocessing
import os
import queue
import socket
import statistics
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import uuid

import torch

from attacks import (
    ASR_CORRECT_DEFAULTS,
    STAGE_ASR_DEFAULTS,
    AttackPlan,
    BackdoorBatchPoisoner,
    evaluate_aa,
    evaluate_ta,
    evaluate_backdoor_suite,
    split_defense_diagnostics,
    wrap_proxy_loader_for_attack,
)
from admission import (
    TeacherAdmissionController,
    TeacherKnowledge,
    TeacherMetadata,
)
from data_utils import (
    FederatedDataPlan,
    build_client_dataloaders_from_plan,
    cleanup_dataloaders,
)
from defense import DefenseResult, KnowledgeDefenseController
from device_utils import make_grad_scaler
from federated_runtime import (
    _decision_metrics,
    _defense_metrics,
    _finite_int,
    _freeze_state_dict,
    _model_is_finite,
    _apply_optional_admission,
    _restore_model,
    _tensor_sha256,
    evaluate_with_loss,
)
from federated_server import FederatedServer
from logits_transport import ClientLogitsPacket, ServerLogitsPacket
from model_factory import build_model
from round_coordinator import (
    CLIENT_BUSY,
    CLIENT_FAILED,
    SemiAsyncRoundCoordinator,
)
from rpc_transport import (
    DEFAULT_MAX_MESSAGE_BYTES,
    RpcFrame,
    RpcProtocolError,
    RpcResponse,
    RpcServer,
    rpc_call,
)
from result_schema import VCAA_ALGORITHM_VERSION
from vcaa import VCAA_SUPPORTED_ALGORITHM_VERSIONS
from vcaa_contribution import OPT_ALGORITHM_VERSION, OPT_ROUND_FIELDS, OPT_TEACHER_FIELDS
from runtime_trace import RuntimeTrace
from trainer import distill_with_logits, local_train, predict_logits


def _resolve_process_device(value) -> torch.device:
    device = torch.device(str(value))
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", 0)
    return device


@dataclass(frozen=True)
class ProcessRuntimeConfig:
    participation_rate: float = 1.0
    quorum_fraction: float = 0.5
    warmup_rounds: int = 1
    soft_deadline_factor: float = 1.5
    hard_deadline_factor: float = 2.0
    soft_deadline_override_s: float = 0.0
    hard_deadline_override_s: float = 0.0
    rpc_timeout_s: float = 1.0
    max_retries: int = 3
    retry_backoff_s: float = 0.05
    poll_interval_s: float = 0.02
    registration_timeout_s: float = 60.0
    shutdown_timeout_s: float = 60.0
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES
    server_device: str = "cpu"
    client_device: str = "cpu"
    amp: bool = False
    max_consecutive_amp_overflows: int = 8
    strict_numeric_checks: bool = False
    client_num_workers: int = 0
    client_torch_threads: int = 1
    client_pin_memory: bool = False
    client_optimizer_momentum: float = 0.0
    client_optimizer_weight_decay: float = 0.0
    loader_mp_context: Optional[str] = None
    server_architecture: str = "resnet18"
    client_architecture: str = "resnet18"
    client_architectures: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.client_architectures is not None and not self.client_architectures:
            raise ValueError("client_architectures cannot be empty.")
        if not 0.0 < float(self.participation_rate) <= 1.0:
            raise ValueError("participation_rate must be in (0, 1].")
        if not 0.0 < float(self.quorum_fraction) <= 1.0:
            raise ValueError("quorum_fraction must be in (0, 1].")
        if int(self.warmup_rounds) < 1:
            raise ValueError("warmup_rounds must be at least 1.")
        if float(self.soft_deadline_factor) <= 0.0:
            raise ValueError("soft_deadline_factor must be positive.")
        if (
            float(self.hard_deadline_factor)
            <= float(self.soft_deadline_factor)
        ):
            raise ValueError(
                "hard_deadline_factor must exceed soft_deadline_factor."
            )
        if float(self.soft_deadline_override_s) < 0.0:
            raise ValueError("soft deadline override cannot be negative.")
        if float(self.hard_deadline_override_s) < 0.0:
            raise ValueError("hard deadline override cannot be negative.")
        if (
            float(self.soft_deadline_override_s) > 0.0
        ) != (
            float(self.hard_deadline_override_s) > 0.0
        ):
            raise ValueError(
                "Absolute soft and hard deadlines must be set together."
            )
        if (
            float(self.soft_deadline_override_s) > 0.0
            and float(self.hard_deadline_override_s)
            <= float(self.soft_deadline_override_s)
        ):
            raise ValueError(
                "hard deadline override must exceed soft override."
            )
        if float(self.rpc_timeout_s) <= 0.0:
            raise ValueError("rpc_timeout_s must be positive.")
        if int(self.max_retries) < 0:
            raise ValueError("max_retries cannot be negative.")
        if float(self.retry_backoff_s) < 0.0:
            raise ValueError("retry_backoff_s cannot be negative.")
        if float(self.poll_interval_s) <= 0.0:
            raise ValueError("poll_interval_s must be positive.")
        if int(self.max_message_bytes) <= 0:
            raise ValueError("max_message_bytes must be positive.")
        if not 0.0 <= float(self.client_optimizer_momentum) < 1.0:
            raise ValueError("client_optimizer_momentum must be in [0, 1).")
        if float(self.client_optimizer_weight_decay) < 0.0:
            raise ValueError("client_optimizer_weight_decay must be nonnegative.")
        if int(self.client_torch_threads) <= 0:
            raise ValueError("client_torch_threads must be positive.")
        if int(self.max_consecutive_amp_overflows) < 1:
            raise ValueError(
                "max_consecutive_amp_overflows must be positive."
            )


@dataclass(frozen=True)
class _MailboxItem:
    packet: ClientLogitsPacket
    received_at_s: float


class _ProcessRpcService:
    def __init__(
        self,
        *,
        coordinator: SemiAsyncRoundCoordinator,
        expected_proxy_samples: int,
        expected_num_classes: int,
    ) -> None:
        self.coordinator = coordinator
        self.expected_proxy_samples = int(expected_proxy_samples)
        self.expected_num_classes = int(expected_num_classes)
        self.mailbox: queue.Queue[_MailboxItem] = queue.Queue()
        self._event_state: Dict[str, Dict[str, object]] = {}
        self._transport_errors: List[str] = []
        self._current_server_round = 0
        self._lock = threading.RLock()

    def set_server_round(self, server_round: int) -> None:
        with self._lock:
            self._current_server_round = int(server_round)

    def handle_rpc(self, request: RpcFrame) -> RpcResponse:
        if request.message_type == "GET_TASK":
            return self._handle_get_task(request)
        if request.message_type == "ACK_ROLLBACK":
            return self._handle_ack_rollback(request)
        if request.message_type == "UPLOAD_KNOWLEDGE":
            return self._handle_upload(request)
        if request.message_type == "TASK_FAILURE":
            return self._handle_task_failure(request)
        raise RpcProtocolError(
            f"Unsupported RPC method={request.message_type!r}."
        )

    def _handle_get_task(self, request: RpcFrame) -> RpcResponse:
        if request.payload:
            raise RpcProtocolError("GET_TASK cannot contain a payload.")
        client_id = int(request.metadata["client_id"])
        pid = int(request.metadata["pid"])
        request_id = str(request.metadata.get("request_id", ""))
        status, task = self.coordinator.get_task(
            client_id=client_id,
            pid=pid,
            request_id=request_id,
        )
        if status == "ROLLBACK":
            if task is None:
                raise RuntimeError("ROLLBACK response is missing a task.")
            return RpcResponse(
                "ROLLBACK",
                {
                    "client_id": client_id,
                    "task_id": str(task.task_id),
                },
            )
        if status != "TASK":
            return RpcResponse(status, {"client_id": client_id})
        if task is None:
            raise RuntimeError("TASK response is missing a task.")
        packet = task.server_logits_packet
        return RpcResponse(
            "TASK",
            task.rpc_metadata(),
            b"" if packet is None else packet.logits_payload,
        )

    def _handle_upload(self, request: RpcFrame) -> RpcResponse:
        raw_packet = request.metadata.get("packet")
        raw_attempt = request.metadata.get("attempt")
        if not isinstance(raw_packet, dict):
            raise RpcProtocolError(
                "UPLOAD_KNOWLEDGE packet metadata is missing."
            )
        if not isinstance(raw_attempt, dict):
            raise RpcProtocolError(
                "UPLOAD_KNOWLEDGE attempt metadata is missing."
            )
        packet = ClientLogitsPacket.from_rpc_parts(
            raw_packet,
            request.payload,
        )
        expected_shape = (
            self.expected_proxy_samples,
            self.expected_num_classes,
        )
        if tuple(packet.logits_shape) != expected_shape:
            raise ValueError(
                "Client logits shape does not match the active proxy."
            )
        packet.decode_logits()
        received_at_s = time.monotonic()
        status = self.coordinator.validate_and_accept(
            packet,
            received_at_s=received_at_s,
        )
        attempt_index = int(raw_attempt["attempt_index"])
        with self._lock:
            state = self._event_state.setdefault(
                packet.packet_id,
                {
                    "packet": packet,
                    "received_at_s": received_at_s,
                    "receive_server_round": int(
                        self._current_server_round
                    ),
                    "first_upload_attempt_at_s": float(
                        raw_attempt["first_upload_attempt_at_s"]
                    ),
                    "injected_upload_delay_s": float(
                        raw_attempt["injected_upload_delay_s"]
                    ),
                    "upload_attempts": attempt_index,
                    "upload_attempt_drop_count": int(
                        raw_attempt["upload_attempt_drop_count"]
                    ),
                    "rpc_timeout_count": int(
                        raw_attempt["rpc_timeout_count"]
                    ),
                    "retry_count": int(raw_attempt["retry_count"]),
                    "duplicate_receive_count": 0,
                    "request_wire_bytes": 0,
                    "response_wire_bytes": 0,
                    "rpc_elapsed_s": float(
                        raw_attempt.get("rpc_elapsed_s", 0.0)
                    ),
                    "transport_status": "accepted",
                },
            )
            state["upload_attempts"] = max(
                int(state["upload_attempts"]),
                attempt_index,
            )
            state["upload_attempt_drop_count"] = max(
                int(state["upload_attempt_drop_count"]),
                int(raw_attempt["upload_attempt_drop_count"]),
            )
            state["rpc_timeout_count"] = max(
                int(state["rpc_timeout_count"]),
                int(raw_attempt["rpc_timeout_count"]),
            )
            state["retry_count"] = max(
                int(state["retry_count"]),
                int(raw_attempt["retry_count"]),
            )
            state["request_wire_bytes"] = int(
                state["request_wire_bytes"]
            ) + int(request.wire_bytes)
            if status == "duplicate":
                state["duplicate_receive_count"] = int(
                    state["duplicate_receive_count"]
                ) + 1
                state["transport_status"] = "duplicate"
        if status == "accepted":
            self.mailbox.put(_MailboxItem(
                packet=packet,
                received_at_s=received_at_s,
            ))
        return RpcResponse(
            "ACK",
            {
                "packet_id": packet.packet_id,
                "status": status,
            },
            delay_s=self.coordinator.ack_delay(
                packet,
                attempt_index,
            ),
            packet_id=packet.packet_id,
        )

    def _handle_ack_rollback(self, request: RpcFrame) -> RpcResponse:
        if request.payload:
            raise RpcProtocolError("ACK_ROLLBACK cannot contain a payload.")
        client_id = int(request.metadata["client_id"])
        pid = int(request.metadata["pid"])
        task_id = str(request.metadata["task_id"])
        self.coordinator.acknowledge_client_rollback(
            client_id=client_id,
            pid=pid,
            task_id=task_id,
        )
        return RpcResponse(
            "ACK",
            {"client_id": client_id, "task_id": task_id, "status": "rollback-restored"},
        )

    def _handle_task_failure(self, request: RpcFrame) -> RpcResponse:
        if request.payload:
            raise RpcProtocolError("TASK_FAILURE cannot contain payload.")
        task_id = str(request.metadata["task_id"])
        reason = str(request.metadata["reason"])
        self.coordinator.mark_failed(task_id, reason)
        return RpcResponse(
            "ACK",
            {"task_id": task_id, "status": "failed-recorded"},
        )

    def record_response_wire(
        self,
        packet_id: str,
        response_wire_bytes: int,
    ) -> None:
        if not packet_id:
            return
        with self._lock:
            state = self._event_state.get(str(packet_id))
            if state is not None:
                state["response_wire_bytes"] = int(
                    state["response_wire_bytes"]
                ) + int(response_wire_bytes)

    def record_transport_error(self, message: str) -> None:
        with self._lock:
            self._transport_errors.append(str(message))

    def drain_mailbox(self) -> List[_MailboxItem]:
        items: List[_MailboxItem] = []
        while True:
            try:
                items.append(self.mailbox.get_nowait())
            except queue.Empty:
                return items

    def mailbox_size(self) -> int:
        return int(self.mailbox.qsize())

    def event_state(self, packet_id: str) -> Dict[str, object]:
        with self._lock:
            return dict(self._event_state[str(packet_id)])

    @property
    def all_event_states(self) -> List[Dict[str, object]]:
        with self._lock:
            return [
                dict(value) for value in self._event_state.values()
            ]

    @property
    def transport_errors(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._transport_errors)


def _restore_client_model(model, state, device, optimizer=None, local_scaler=None, distillation_scaler=None):
    if "model" in state and "optimizer" in state:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        restore_scaler_state(local_scaler, state["local_scaler"])
        restore_scaler_state(distillation_scaler, state["distillation_scaler"])
        restore_rng_state(state["rng"])
        return int(state["local_model_version"])
    model.load_state_dict(state, strict=True)
    model.to(device)


def _client_task_from_response(
    response: RpcFrame,
) -> Tuple[Dict[str, object], Optional[ServerLogitsPacket]]:
    metadata = dict(response.metadata)
    server_metadata = metadata.get("server_logits")
    if server_metadata is None:
        if response.payload:
            raise RpcProtocolError(
                "Task has server payload without server metadata."
            )
        return metadata, None
    if not isinstance(server_metadata, dict):
        raise RpcProtocolError("server_logits metadata is invalid.")
    packet = ServerLogitsPacket.from_rpc_parts(
        server_metadata,
        response.payload,
    )
    return metadata, packet


def _send_task_failure(
    host: str,
    port: int,
    *,
    client_id: int,
    task_id: str,
    reason: str,
    timeout_s: float,
    max_message_bytes: int,
) -> None:
    rpc_call(
        host,
        port,
        message_type="TASK_FAILURE",
        metadata={
            "client_id": int(client_id),
            "task_id": str(task_id),
            "reason": str(reason),
        },
        timeout_s=float(timeout_s),
        max_message_bytes=int(max_message_bytes),
    )


def _send_rollback_ack(
    host: str,
    port: int,
    *,
    client_id: int,
    task_id: str,
    timeout_s: float,
    max_message_bytes: int,
) -> None:
    rpc_call(
        host,
        port,
        message_type="ACK_ROLLBACK",
        metadata={
            "client_id": int(client_id),
            "pid": int(os.getpid()),
            "task_id": str(task_id),
        },
        timeout_s=float(timeout_s),
        max_message_bytes=int(max_message_bytes),
    )


def _get_task_with_retry(
    *,
    host: str,
    port: int,
    client_id: int,
    request_id: str,
    pid: int,
    config: ProcessRuntimeConfig,
    deadline_s: float,
) -> Tuple[RpcFrame, int, float]:
    """Fetch one task, retrying only transient TCP delivery failures.

    ``GET_TASK`` carries a request id and the coordinator replays the same
    response for a repeated id.  Therefore a timeout after the server has
    already assigned a task cannot cause a second task assignment or silently
    drop the first task.
    """

    attempt = 0
    while True:
        try:
            return rpc_call(
                host,
                port,
                message_type="GET_TASK",
                metadata={
                    "client_id": int(client_id),
                    "pid": int(pid),
                    "request_id": str(request_id),
                },
                timeout_s=float(config.rpc_timeout_s),
                max_message_bytes=int(config.max_message_bytes),
            )
        except (OSError, TimeoutError):
            if time.monotonic() >= float(deadline_s):
                raise
            attempt += 1
            backoff = min(
                0.5,
                max(float(config.retry_backoff_s), 0.01)
                * (2 ** min(attempt - 1, 5)),
            )
            time.sleep(backoff)


def _client_process_main(
    *,
    client_id: int,
    host: str,
    port: int,
    data_plan: FederatedDataPlan,
    dataset_name: str,
    config: ProcessRuntimeConfig,
    seed: int,
    error_queue,
    attack_plan: Optional[AttackPlan] = None,
    attack_stats_queue=None,
) -> None:
    """Persistent spawned Client owning model, private data and retries."""

    dataloaders = None
    active_task_id = ""
    try:
        torch.set_num_threads(int(config.client_torch_threads))
        torch.manual_seed(int(seed) + 10000 + int(client_id))
        device = _resolve_process_device(config.client_device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "client_device requests CUDA but CUDA is unavailable."
                )
            device_count = int(torch.cuda.device_count())
            assert device.index is not None
            if not 0 <= int(device.index) < device_count:
                raise RuntimeError(
                    f"client_device={device} is outside the visible CUDA "
                    f"device range [0, {device_count})."
                )
            torch.cuda.set_device(int(device.index))
        private_loader, proxy_input_loader = (
            build_client_dataloaders_from_plan(
                data_plan,
                client_id=int(client_id),
                num_workers=int(config.client_num_workers),
                pin_memory=bool(config.client_pin_memory),
                loader_mp_context=config.loader_mp_context,
            )
        )
        worker_proxy_labels = None
        if (
            attack_plan is not None
            and float(attack_plan.config.proxy_poison_ratio) > 0.0
            and hasattr(proxy_input_loader.dataset, "dataset")
            and hasattr(proxy_input_loader.dataset, "indices")
        ):
            base_train = proxy_input_loader.dataset.dataset
            worker_proxy_labels = [
                int(base_train[int(i)][1])
                for i in proxy_input_loader.dataset.indices
            ]
        proxy_input_loader, worker_triggered_proxy = wrap_proxy_loader_for_attack(
            proxy_input_loader,
            plan=attack_plan,
            include_labels=False,
            proxy_labels=worker_proxy_labels,
        )
        dataloaders = {
            "private": private_loader,
            "proxy_input": proxy_input_loader,
        }
        client_architecture = (
            config.client_architectures[int(client_id)]
            if config.client_architectures is not None
            and int(client_id) < len(config.client_architectures)
            else config.client_architecture
        )
        model = build_model(
            str(client_architecture),
            dataset_name=dataset_name,
            device=device,
        )
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=float(config.client_optimizer_momentum),
            weight_decay=float(config.client_optimizer_weight_decay),
        )
        local_scaler = make_grad_scaler(
            device,
            enabled=bool(config.amp),
        )
        distillation_scaler = make_grad_scaler(
            device,
            enabled=bool(config.amp),
        )
        local_model_version = 0
        poisoner = (
            BackdoorBatchPoisoner(plan=attack_plan, client_id=int(client_id))
            if attack_plan is not None and attack_plan.is_malicious(client_id)
            else None
        )
        task_snapshots: Dict[str, Dict[str, object]] = {}
        registered = False

        while True:
            request_id = uuid.uuid4().hex
            retry_deadline = time.monotonic() + (
                float(config.registration_timeout_s)
                if not registered
                else max(
                    5.0,
                    float(config.rpc_timeout_s)
                    * max(2, int(config.max_retries) + 1),
                )
            )
            response, _, _ = _get_task_with_retry(
                host=host,
                port=port,
                client_id=int(client_id),
                request_id=request_id,
                pid=os.getpid(),
                config=config,
                deadline_s=retry_deadline,
            )
            registered = True
            if response.message_type == "STOP":
                break
            if response.message_type == "ROLLBACK":
                rollback_task_id = str(response.metadata["task_id"])
                rollback_snapshot = task_snapshots.get(rollback_task_id)
                if rollback_snapshot is None:
                    raise RuntimeError(
                        f"Missing client checkpoint for rollback task {rollback_task_id}."
                    )
                local_model_version = _restore_client_model(model, rollback_snapshot, device,
                    optimizer, local_scaler, distillation_scaler)
                _send_rollback_ack(
                    host,
                    port,
                    client_id=int(client_id),
                    task_id=rollback_task_id,
                    timeout_s=float(config.rpc_timeout_s),
                    max_message_bytes=int(config.max_message_bytes),
                )
                task_snapshots.pop(rollback_task_id, None)
                continue
            if response.message_type == "NO_TASK":
                time.sleep(float(config.poll_interval_s))
                continue
            if response.message_type != "TASK":
                raise RpcProtocolError(
                    f"Unexpected GET_TASK response={response.message_type}."
                )
            task, server_packet = _client_task_from_response(response)
            active_task_id = str(task["task_id"])
            snapshot = {"model": {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor)
                                      else copy.deepcopy(value) for key, value in model.state_dict().items()},
                        "optimizer": copy.deepcopy(optimizer.state_dict()),
                        "local_scaler": copy.deepcopy(scaler_state_dict(local_scaler)),
                        "distillation_scaler": copy.deepcopy(scaler_state_dict(distillation_scaler)),
                        "local_model_version": local_model_version, "rng": capture_rng_state()}
            task_snapshots[active_task_id] = snapshot
            source_round = int(task["source_round"])
            if worker_triggered_proxy is not None:
                worker_triggered_proxy.set_round(source_round)
            numeric_context = {
                "round": source_round,
                "sender": f"client:{int(client_id)}",
                "receiver": "client-model",
                "key": f"task:{active_task_id}",
            }
            local_numeric_stats: Dict[str, object] = {}
            distillation_numeric_stats: Dict[str, object] = {}
            compute_started_at_s = time.monotonic()
            proxy_kd_batches = None
            joint_kd = bool(task.get("joint_client_distillation", False))
            try:
                if bool(task["enable_client_distillation"]):
                    if server_packet is None:
                        raise RuntimeError(
                            "Reverse distillation task lacks server logits."
                        )
                    if server_packet.proxy_version != str(
                        task["proxy_version"]
                    ):
                        raise ValueError(
                            "Server logits proxy_version mismatch."
                        )
                    if joint_kd:
                        if float(task.get("client_kd_weight", 0)) <= 0:
                            raise ValueError("Joint KD task requires a positive frozen weight")
                        proxy_kd_batches = ProxyKDBatches(proxy_input_loader, server_packet.decode_logits())
                    else:
                        distill_with_logits(
                            model,
                            proxy_input_loader,
                            server_packet.decode_logits(),
                            device=device,
                            lr=max(float(task["learning_rate"]) * 0.2, 1e-4),
                            epochs=1,
                            temperature=float(
                                task["distillation_temperature"]
                            ),
                            amp=bool(config.amp),
                            strict_numeric_checks=bool(
                                config.strict_numeric_checks
                            ),
                            numeric_stats=distillation_numeric_stats,
                            numeric_context=numeric_context,
                            scaler=distillation_scaler,
                            max_consecutive_amp_overflows=int(
                                config.max_consecutive_amp_overflows
                            ),
                        )
                if poisoner is not None:
                    poisoner.start_round(source_round)
                effective_local_epochs = int(task["local_epochs"])
                if (
                    poisoner is not None
                    and attack_plan is not None
                    and attack_plan.active_for(client_id, source_round)
                ):
                    effective_local_epochs *= int(
                        attack_plan.config.malicious_local_epoch_multiplier
                    )
                local_train(
                    model,
                    private_loader,
                    device=device,
                    lr=float(task["learning_rate"]),
                    epochs=effective_local_epochs,
                    amp=bool(config.amp),
                    strict_numeric_checks=bool(
                        config.strict_numeric_checks
                    ),
                    numeric_stats=local_numeric_stats,
                    optimizer=optimizer,
                    batch_transform=poisoner,
                    round_number=source_round,
                    proxy_kd_batches=proxy_kd_batches,
                    client_kd_weight=float(task.get("client_kd_weight", 0.0)) if joint_kd else 0.0,
                    distill_temperature=float(task["distillation_temperature"]),
                    # Keep the public reverse-KD exposure independent from
                    # attack-only private epoch multipliers.
                    proxy_kd_passes=int(task["local_epochs"]),
                    numeric_context=numeric_context,
                    scaler=local_scaler,
                    max_consecutive_amp_overflows=int(
                        config.max_consecutive_amp_overflows
                    ),
                )
                if attack_stats_queue is not None:
                    stats = poisoner.round_stats if poisoner is not None else None
                    attack_stats_queue.put({
                        "task_id": active_task_id,
                        "client_id": int(client_id),
                        "source_round": source_round,
                        "is_malicious": bool(
                            attack_plan is not None
                            and attack_plan.is_malicious(client_id)
                        ),
                        "attack_active": bool(
                            attack_plan is not None
                            and attack_plan.active_for(client_id, source_round)
                        ),
                        "poisoned_samples": int(
                            stats.poisoned if stats is not None else 0
                        ),
                        "eligible_poison_samples": int(
                            stats.eligible if stats is not None else 0
                        ),
                        "poisoned_batches": int(
                            stats.poisoned_batches if stats is not None else 0
                        ),
                        "dba_trigger_part": (
                            int(attack_plan.dba_part(client_id))
                            if attack_plan is not None
                            and attack_plan.config.attack_type == "dba"
                            and attack_plan.is_malicious(client_id)
                            else -1
                        ),
                    })
                if not _model_is_finite(model):
                    raise RuntimeError(
                        "Client model became non-finite after local update."
                )
                local_model_version += int(local_numeric_stats.get("optimizer_step_count", 0) > 0)
                inference_started = time.monotonic()
                logits = predict_logits(
                    model,
                    proxy_input_loader,
                    device=device,
                    amp=bool(config.amp),
                )
                natural_compute_finished_at_s = time.monotonic()
                proxy_inference_time_s = (
                    natural_compute_finished_at_s - inference_started
                )
                if not bool(torch.isfinite(logits).all().item()):
                    raise RuntimeError(
                        "Client proxy inference produced non-finite logits."
                    )
            except Exception:
                local_model_version = _restore_client_model(model, snapshot, device,
                    optimizer, local_scaler, distillation_scaler)
                raise

            actual_compute_time_s = (
                natural_compute_finished_at_s - compute_started_at_s
            )
            factor = float(task["compute_slowdown_factor"])
            injected_compute_delay_s = max(
                0.0,
                actual_compute_time_s * factor - actual_compute_time_s,
            )
            if injected_compute_delay_s > 0.0:
                time.sleep(injected_compute_delay_s)
            compute_finished_at_s = time.monotonic()
            generated_at_s = compute_finished_at_s
            total_compute_phase_s = (
                time.monotonic() - compute_started_at_s
            )
            packet = ClientLogitsPacket.from_logits(
                client_id=int(client_id),
                model_round=int(task["source_round"]),
                generated_at_s=generated_at_s,
                query_id=str(task["proxy_version"]),
                logits=logits,
                task_id=active_task_id,
                source_round=int(task["source_round"]),
                base_server_round=int(task["base_server_round"]),
                local_model_version=local_model_version,
                proxy_version=str(task["proxy_version"]),
                dispatched_at_s=float(task["dispatched_at_s"]),
                compute_started_at_s=compute_started_at_s,
                compute_finished_at_s=compute_finished_at_s,
                actual_compute_time_s=actual_compute_time_s,
                injected_compute_delay_s=injected_compute_delay_s,
                total_compute_phase_s=total_compute_phase_s,
                proxy_inference_time_s=proxy_inference_time_s,
                client_pid=os.getpid(),
                local_train_count=1,
                predict_logits_calls=1,
                local_amp_overflow_count=int(
                    local_numeric_stats.get("amp_overflow_count", 0)
                ),
                distillation_amp_overflow_count=int(
                    distillation_numeric_stats.get(
                        "amp_overflow_count",
                        0,
                    )
                ),
                optimizer_step_skipped_count=int(
                    local_numeric_stats.get(
                        "optimizer_step_skipped_count",
                        0,
                    )
                    + distillation_numeric_stats.get(
                        "optimizer_step_skipped_count",
                        0,
                    )
                ),
                local_optimizer_step_count=int(
                    local_numeric_stats.get("optimizer_step_count", 0)
                ),
                distillation_optimizer_step_count=int(
                    local_numeric_stats.get("client_kd_optimizer_step_count", 0)
                    if joint_kd
                    else distillation_numeric_stats.get("optimizer_step_count", 0)
                ),
            )
            upload_delay_s = float(task["upload_delay_s"])
            if upload_delay_s > 0.0:
                time.sleep(upload_delay_s)
            first_upload_attempt_at_s = time.monotonic()
            drop_count = 0
            timeout_count = 0
            rpc_elapsed_total = 0.0
            acknowledged = False
            total_attempts = 1 + int(config.max_retries)
            dropped_attempts = {
                int(attempt)
                for attempt in task["dropped_attempts"]
            }
            for attempt_index in range(1, total_attempts + 1):
                if attempt_index in dropped_attempts:
                    drop_count += 1
                    if attempt_index < total_attempts:
                        time.sleep(float(config.retry_backoff_s))
                    continue
                attempt_metadata = {
                    "attempt_index": attempt_index,
                    "first_upload_attempt_at_s": (
                        first_upload_attempt_at_s
                    ),
                    "injected_upload_delay_s": upload_delay_s,
                    "upload_attempt_drop_count": drop_count,
                    "rpc_timeout_count": timeout_count,
                    "retry_count": attempt_index - 1,
                    "rpc_elapsed_s": rpc_elapsed_total,
                }
                rpc_started = time.monotonic()
                try:
                    upload_response, _, rpc_elapsed = rpc_call(
                        host,
                        port,
                        message_type="UPLOAD_KNOWLEDGE",
                        metadata={
                            "packet": packet.rpc_metadata(),
                            "attempt": attempt_metadata,
                        },
                        payload=packet.logits_payload,
                        timeout_s=float(config.rpc_timeout_s),
                        max_message_bytes=int(
                            config.max_message_bytes
                        ),
                    )
                    rpc_elapsed_total += float(rpc_elapsed)
                except (socket.timeout, TimeoutError):
                    rpc_elapsed_total += time.monotonic() - rpc_started
                    timeout_count += 1
                    if attempt_index < total_attempts:
                        time.sleep(float(config.retry_backoff_s))
                    continue
                if upload_response.message_type != "ACK":
                    raise RpcProtocolError(
                        "UPLOAD_KNOWLEDGE did not return ACK."
                    )
                if (
                    str(upload_response.metadata["packet_id"])
                    != packet.packet_id
                ):
                    raise RpcProtocolError("ACK packet_id mismatch.")
                status = str(upload_response.metadata["status"])
                if status not in {"accepted", "duplicate"}:
                    raise RpcProtocolError(
                        f"Unexpected ACK status={status!r}."
                    )
                acknowledged = True
                break
            if not acknowledged:
                raise RuntimeError(
                    f"Client {client_id} exhausted upload retries for "
                    f"packet {packet.packet_id}."
                )
            active_task_id = ""
            task_snapshots.pop(str(task["task_id"]), None)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if active_task_id:
            try:
                _send_task_failure(
                    host,
                    port,
                    client_id=int(client_id),
                    task_id=active_task_id,
                    reason=reason,
                    timeout_s=float(config.rpc_timeout_s),
                    max_message_bytes=int(config.max_message_bytes),
                )
            except (OSError, RpcProtocolError, TimeoutError) as report_exc:
                reason += (
                    f"; failure-report-error={type(report_exc).__name__}: "
                    f"{report_exc}"
                )
        error_queue.put({
            "client_id": int(client_id),
            "pid": int(os.getpid()),
            "error": reason,
        })
        raise
    finally:
        cleanup_dataloaders(dataloaders)


def _wait_for_clients(
    *,
    coordinator: SemiAsyncRoundCoordinator,
    processes: Sequence[multiprocessing.Process],
    error_queue,
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + float(timeout_s)
    while not coordinator.all_clients_registered():
        _raise_child_error(error_queue, processes)
        if time.monotonic() >= deadline:
            raise TimeoutError("Client process registration timed out.")
        time.sleep(0.02)


def _raise_child_error(error_queue, processes) -> None:
    try:
        failure = error_queue.get_nowait()
    except queue.Empty:
        failure = None
    if failure is not None:
        raise RuntimeError(
            "Client process failure: "
            f"client_id={failure['client_id']} pid={failure['pid']} "
            f"error={failure['error']}"
        )
    for process in processes:
        if process.exitcode not in {None, 0}:
            raise RuntimeError(
                f"Client process pid={process.pid} exited with "
                f"code={process.exitcode}."
            )


def _stop_client_processes(
    processes: Sequence[multiprocessing.Process],
    *,
    graceful_timeout_s: float = 2.0,
) -> None:
    """Stop spawned Clients without abandoning bootstrap/semaphore state."""

    deadline = time.monotonic() + max(0.0, float(graceful_timeout_s))
    for process in processes:
        if not process.is_alive():
            process.join(timeout=0.0)
            continue
        remaining = max(0.0, deadline - time.monotonic())
        process.join(timeout=remaining)
    alive = [process for process in processes if process.is_alive()]
    for process in alive:
        process.terminate()
    for process in alive:
        process.join(timeout=5.0)
    stubborn = [process for process in alive if process.is_alive()]
    for process in stubborn:
        process.kill()
    for process in stubborn:
        process.join(timeout=5.0)
    for process in processes:
        if not process.is_alive():
            try:
                process.close()
            except ValueError:
                pass


def _deadline_values(
    config: ProcessRuntimeConfig,
    reference_time_s: Optional[float],
) -> Tuple[float, float]:
    if float(config.soft_deadline_override_s) > 0.0:
        return (
            float(config.soft_deadline_override_s),
            float(config.hard_deadline_override_s),
        )
    reference = (
        max(float(reference_time_s), 1e-3)
        if reference_time_s is not None
        else max(1.0, float(config.rpc_timeout_s) * 4.0)
    )
    return (
        float(config.soft_deadline_factor) * reference,
        float(config.hard_deadline_factor) * reference,
    )


def _wait_collection_window(
    *,
    service: _ProcessRpcService,
    coordinator: SemiAsyncRoundCoordinator,
    processes: Sequence[multiprocessing.Process],
    error_queue,
    dispatched_count: int,
    quorum_required: int,
    soft_deadline_s: float,
    hard_deadline_s: float,
    warmup: bool,
) -> bool:
    started = time.monotonic()
    soft_at = started + float(soft_deadline_s)
    hard_at = started + float(hard_deadline_s)
    while True:
        _raise_child_error(error_queue, processes)
        available = service.mailbox_size()
        if warmup and available >= int(dispatched_count):
            return available >= int(quorum_required)
        now = time.monotonic()
        if now >= soft_at and available >= int(quorum_required):
            return True
        if now >= hard_at:
            return available >= int(quorum_required)
        time.sleep(0.01)


def _require_warmup_progress(
    *,
    warmup: bool,
    dispatched_count: int,
    available_packets: int,
    hard_deadline_s: float,
) -> None:
    if (
        bool(warmup)
        and int(dispatched_count) > 0
        and int(available_packets) == 0
    ):
        raise TimeoutError(
            "Process runtime warmup received no ClientLogitsPacket before "
            f"the {float(hard_deadline_s):.3f}s hard deadline after "
            f"dispatching {int(dispatched_count)} clients. Client tasks "
            "may still be training; increasing shutdown timeout does not "
            "accelerate them. Increase --client-torch-threads when CPU "
            "capacity permits, use a larger warmup hard deadline, or run "
            "a separately labelled smaller real-data smoke configuration."
        )


def _nan() -> float:
    return float("nan")


def _event_from_item(
    item: _MailboxItem,
    *,
    consumed_round: int,
    consumed_at_s: float,
    state: Dict[str, object],
) -> Dict[str, object]:
    packet = item.packet
    version_lag = int(consumed_round) - int(packet.source_round)
    base_version_lag = (
        int(consumed_round) - int(packet.base_server_round)
    )
    return {
        "client_id": int(packet.client_id),
        "client_pid": int(packet.client_pid),
        "task_id": packet.task_id,
        "packet_id": packet.packet_id,
        "payload_sha256": packet.payload_sha256,
        "inference_sha256": packet.inference_sha256,
        "source_round": int(packet.source_round),
        "base_server_round": int(packet.base_server_round),
        "receive_server_round": int(state["receive_server_round"]),
        "consumed_round": int(consumed_round),
        "local_model_version": int(packet.local_model_version),
        "dispatch_at_s": float(packet.dispatched_at_s),
        "dispatched_at_s": float(packet.dispatched_at_s),
        "compute_started_at_s": float(packet.compute_started_at_s),
        "compute_finished_at_s": float(packet.compute_finished_at_s),
        "generated_at_s": float(packet.generated_at_s),
        "first_upload_attempt_at_s": float(
            state["first_upload_attempt_at_s"]
        ),
        "received_at_s": float(item.received_at_s),
        "consumed_at_s": float(consumed_at_s),
        "actual_compute_time_s": float(
            packet.actual_compute_time_s
        ),
        "proxy_inference_time_s": float(
            packet.proxy_inference_time_s
        ),
        "injected_compute_delay_s": float(
            packet.injected_compute_delay_s
        ),
        "total_compute_phase_s": float(
            packet.total_compute_phase_s
        ),
        "injected_upload_delay_s": float(
            state["injected_upload_delay_s"]
        ),
        "knowledge_age_s": (
            float(consumed_at_s) - float(packet.generated_at_s)
        ),
        "transport_age_s": (
            float(item.received_at_s) - float(packet.generated_at_s)
        ),
        "queue_age_s": (
            float(consumed_at_s) - float(item.received_at_s)
        ),
        "version_lag": int(version_lag),
        "base_version_lag": int(base_version_lag),
        "upload_attempts": int(state["upload_attempts"]),
        "upload_attempt_drop_count": int(
            state["upload_attempt_drop_count"]
        ),
        "rpc_timeout_count": int(state["rpc_timeout_count"]),
        "retry_count": int(state["retry_count"]),
        "duplicate_receive_count": int(
            state["duplicate_receive_count"]
        ),
        "rpc_elapsed_s": max(
            0.0,
            float(item.received_at_s)
            - float(state["first_upload_attempt_at_s"]),
        ),
        "payload_bytes": int(packet.payload_bytes),
        "wire_bytes": (
            int(state["request_wire_bytes"])
            + int(state["response_wire_bytes"])
        ),
        "logits_dtype": packet.logits_dtype,
        "logits_shape": "x".join(map(str, packet.logits_shape)),
        "proxy_version": packet.proxy_version,
        "local_train_count": int(packet.local_train_count),
        "predict_logits_calls": int(packet.predict_logits_calls),
        "local_amp_overflow_count": int(
            packet.local_amp_overflow_count
        ),
        "distillation_amp_overflow_count": int(
            packet.distillation_amp_overflow_count
        ),
        "optimizer_step_skipped_count": int(
            packet.optimizer_step_skipped_count
        ),
        "local_optimizer_step_count": int(
            packet.local_optimizer_step_count
        ),
        "distillation_optimizer_step_count": int(
            packet.distillation_optimizer_step_count
        ),
        "transport_status": str(state["transport_status"]),
        "rpc_accept_status": "accepted",
        "vcaa_version_score": _nan(),
        "vcaa_version_lag_score": _nan(),
        "vcaa_age_score": _nan(),
        "vcaa_content_score": _nan(),
        "vcaa_final_score": _nan(),
        "vcaa_threshold": _nan(),
        "proxy_accuracy": _nan(),
        "mean_entropy": _nan(),
        "mean_kl": _nan(),
        "admitted": _nan(),
        "vcaa_timestamp_valid": _nan(),
        "vcaa_content_valid": _nan(),
        "vcaa_content_gate_active": _nan(),
        "vcaa_content_rejection_reason": "",
        "vcaa_rejection_reason": "",
        "vcaa_effective_age_half_life_s": _nan(),
        "vcaa_effective_max_knowledge_age_s": _nan(),
        "vcaa_age_scale_mode": "",
        "niabd_anomaly_fraction": _nan(),
        "niabd_mean_suppression": _nan(),
    }


def _unconsumed_event_from_state(
    state: Dict[str, object],
) -> Dict[str, object]:
    packet = state["packet"]
    if not isinstance(packet, ClientLogitsPacket):
        raise TypeError("Runtime event state has no ClientLogitsPacket.")
    received_at_s = float(state["received_at_s"])
    event = _event_from_item(
        _MailboxItem(packet=packet, received_at_s=received_at_s),
        consumed_round=int(packet.source_round),
        # This packet is retained in the mailbox and has not been consumed.
        # Use an unknown consume time rather than equating receipt with use.
        consumed_at_s=_nan(),
        state=state,
    )
    event.update({
        "receive_server_round": int(state["receive_server_round"]),
        "consumed_round": _nan(),
        "consumed_at_s": _nan(),
        "knowledge_age_s": _nan(),
        "queue_age_s": _nan(),
        "version_lag": _nan(),
        "base_version_lag": _nan(),
        "vcaa_version_score": _nan(),
        "vcaa_version_lag_score": _nan(),
        "vcaa_age_score": _nan(),
        "vcaa_content_score": _nan(),
        "vcaa_final_score": _nan(),
        "vcaa_threshold": _nan(),
        "proxy_accuracy": _nan(),
        "mean_entropy": _nan(),
        "mean_kl": _nan(),
        "admitted": _nan(),
        "vcaa_timestamp_valid": _nan(),
        "vcaa_content_valid": _nan(),
        "vcaa_content_gate_active": _nan(),
        "vcaa_content_rejection_reason": "",
        "vcaa_rejection_reason": "",
        "vcaa_effective_age_half_life_s": _nan(),
        "vcaa_effective_max_knowledge_age_s": _nan(),
        "vcaa_age_scale_mode": "",
        "niabd_anomaly_fraction": _nan(),
        "niabd_mean_suppression": _nan(),
        "transport_status": "accepted-unconsumed",
    })
    return event


def _drain_attack_stats(attack_stats_queue, cache: Dict[str, Dict[str, object]]) -> None:
    if attack_stats_queue is None:
        return
    while True:
        try:
            record = attack_stats_queue.get_nowait()
        except queue.Empty:
            return
        if not isinstance(record, dict) or "task_id" not in record:
            raise RuntimeError("Client attack stats queue returned an invalid record.")
        cache[str(record["task_id"])] = dict(record)


def _apply_attack_stats_to_event(
    event: Dict[str, object],
    *,
    attack_record: Optional[Dict[str, object]],
    attack_plan: Optional[AttackPlan],
    plan_round: int,
) -> None:
    """Attach auditable plan/source/stat identities to one consumed packet.

    ``attack_plan_active`` describes the server's current-round schedule;
    ``attack_source_active`` describes the schedule for the packet's actual
    source round.  Poison counts are left missing when the client record has
    not arrived or does not match the packet, rather than being converted to
    an observed zero.
    """

    client_id = int(event["client_id"])
    source_round = int(event["source_round"])
    event["attack_plan_active"] = bool(
        attack_plan is not None
        and attack_plan.config.active(int(plan_round))
    )
    source_active = bool(
        attack_plan is not None
        and attack_plan.active_for(client_id, source_round)
    )
    event["attack_source_active"] = source_active
    # Preserve the historical event field as the source-round meaning.
    event["attack_active"] = source_active
    event["attack_stats_source_round"] = (
        int(attack_record["source_round"])
        if attack_record is not None and "source_round" in attack_record
        else _nan()
    )
    mismatch_reason = None
    if attack_record is None:
        mismatch_reason = "not_received_before_consume"
    elif int(attack_record.get("client_id", -1)) != client_id:
        mismatch_reason = "client_id_mismatch"
    elif int(attack_record.get("source_round", -1)) != source_round:
        mismatch_reason = "source_round_mismatch"
    if mismatch_reason is not None:
        event.update({
            "poisoned_samples": _nan(),
            "eligible_poison_samples": _nan(),
            "poisoned_batches": _nan(),
            "attack_stats_missing": 1,
            "attack_stats_missing_reason": mismatch_reason,
        })
        return
    event.update({
        "poisoned_samples": int(attack_record["poisoned_samples"]),
        "eligible_poison_samples": int(
            attack_record["eligible_poison_samples"]
        ),
        "poisoned_batches": int(attack_record["poisoned_batches"]),
        "attack_stats_missing": 0,
        "attack_stats_missing_reason": "",
    })


def _append_metric(metrics: Dict[str, object], key: str, value) -> None:
    values = metrics.setdefault(key, [])
    if not isinstance(values, list):
        raise TypeError(f"Metric {key} is not appendable.")
    values.append(value)


def _initialize_metrics(
    *,
    num_clients: int,
    admission_controller,
    defense_controller,
    config: ProcessRuntimeConfig,
    attack_plan: Optional[AttackPlan] = None,
    aggregation_rule: str = "mean-soft-probabilities",
) -> Dict[str, object]:
    return {
        "topology": "server-client",
        "runtime": "process-semi-async",
        "knowledge_interface": "localhost-tcp-serialized-proxy-logits",
        "aggregation_rule": str(aggregation_rule),
        "server_role": "global-student",
        "client_role": "persistent-process-local-teacher",
        "num_clients": int(num_clients),
        "server_device": str(config.server_device),
        "client_device": str(
            _resolve_process_device(config.client_device)
        ),
        "admission_method": (
            admission_controller.name
            if admission_controller is not None
            else "none"
        ),
        "vcaa_enabled": int(admission_controller is not None),
        "defense_method": (
            defense_controller.name
            if defense_controller is not None
            else "none"
        ),
        "niabd_enabled": int(defense_controller is not None),
        "runtime_events": [],
        "vcaa_history_size": [],
        "teacher_admission_records": [],
        "vcaa_contribution_records": [],
        "vcaa_algorithm_version": getattr(admission_controller, "algorithm_version", "none"),
        "teacher_defense_records": [],
        "attack_type": (
            attack_plan.config.attack_type if attack_plan is not None else "none"
        ),
        "attack_plan_id": (
            attack_plan.identity if attack_plan is not None else ""
        ),
        "target_label": (
            int(attack_plan.config.target_label) if attack_plan is not None else -1
        ),
        "malicious_client_ids": (
            list(attack_plan.malicious_client_ids) if attack_plan is not None else []
        ),
        "malicious_fraction": (
            float(attack_plan.config.malicious_fraction) if attack_plan is not None else 0.0
        ),
        "poison_ratio": (
            float(attack_plan.config.poison_ratio) if attack_plan is not None else 0.0
        ),
        "attack_start_round": (
            int(attack_plan.config.attack_start_round) if attack_plan is not None else -1
        ),
        "ta": [],
        "ta_numerator": [],
        "ta_denominator": [],
        "ta_valid": [],
        "ta_nonfinite_batches": [],
        "ta_test_dataset_identity": [],
        "aa": [],
        "aa_numerator": [],
        "aa_denominator": [],
        "aa_valid": [],
        "aa_nonfinite_batches": [],
        "aa_invalid_reason": [],
        "clean_target_rate": [],
        "clean_target_numerator": [],
        "clean_target_denominator": [],
        "clean_target_valid": [],
        "trigger_lift": [],
        **{key: [] for key in ASR_CORRECT_DEFAULTS},
        **{key: [] for key in STAGE_ASR_DEFAULTS},
        "aa_target_label": [],
        "aa_trigger_type": [],
        "aa_trigger_size": [],
        "aa_trigger_value": [],
        "aa_evaluation_round": [],
        "aa_test_dataset_identity": [],
        "backdoor_client_records": [],
        "student_snapshot_sha256": [],
        "student_snapshot_source_round": [],
        "transaction_id": [],
        "transaction_status": [],
        "rollback_reason": [],
        "received_teachers": [],
        "drift_recovery_candidates": [],
        "memory_update_teachers": [],
        "niabd_defense_available": [],
        "niabd_purification_applied": [],
        "niabd_memory_updated": [],
    }


def run_fedagg_server_client_process_async(
    *,
    server_model,
    server_dataloaders: Dict[str, object],
    data_plan: FederatedDataPlan,
    trace: RuntimeTrace,
    config: ProcessRuntimeConfig,
    local_epochs: int,
    rounds: int,
    learning_rate: float,
    distill_temperature: float,
    admission_controller: Optional[TeacherAdmissionController] = None,
    defense_controller: Optional[KnowledgeDefenseController] = None,
    enable_client_distillation: bool = True,
    aggregation_rule: str = "mean-soft-probabilities",
    aggregation_trim_fraction: float = 0.1,
    clean_ce_weight: float = 0.05,
    checkpoint_callback: Optional[Callable[[int, Dict[str, object]], None]] = None,
    attack_plan: Optional[AttackPlan] = None,
    training_policy: Optional[TrainingPolicy] = None,
) -> Dict[str, object]:
    """Run real persistent Client processes through localhost TCP RPC."""

    if getattr(admission_controller, "algorithm_version", None) == OPT_ALGORITHM_VERSION:
        if float(admission_controller.config.contribution_temperature) != float(distill_temperature):
            raise ValueError("VCAA contribution temperature must match distillation temperature.")
        if aggregation_rule not in {"mean-soft-probabilities", "mean-probabilities"}:
            raise ValueError("VCAA contribution optimization requires weighted probability aggregation.")

    if int(rounds) != int(trace.rounds):
        raise ValueError("Runtime trace rounds do not match the run.")
    if data_plan.num_clients != int(trace.num_clients):
        raise ValueError("Runtime trace client count does not match data plan.")
    if (
        config.client_architectures is not None
        and len(config.client_architectures) != int(data_plan.num_clients)
    ):
        raise ValueError(
            "Process client_architectures must contain one value per client."
        )
    if attack_plan is not None and int(attack_plan.num_clients) != data_plan.num_clients:
        raise ValueError("Attack plan client count does not match data plan.")
    proxy_loader = server_dataloaders.get("proxy")
    test_loader = server_dataloaders.get("test")
    if proxy_loader is None or test_loader is None:
        raise ValueError("Server proxy and test loaders are required.")
    proxy_loader, server_triggered_proxy = wrap_proxy_loader_for_attack(
        proxy_loader,
        plan=attack_plan,
        include_labels=True,
    )
    server = FederatedServer(
        model=server_model,
        proxy_loader=proxy_loader,
        device=torch.device(config.server_device),
        amp=bool(config.amp),
        strict_numeric_checks=bool(config.strict_numeric_checks),
        training_policy=training_policy,
    )
    initial_logits = server.student_proxy_logits()
    if initial_logits.ndim != 2:
        raise ValueError("Server proxy logits must be two-dimensional.")
    coordinator = SemiAsyncRoundCoordinator(
        trace=trace,
        proxy_version=data_plan.proxy_version,
        local_epochs=int(local_epochs),
        learning_rate=float(learning_rate),
        distillation_temperature=float(distill_temperature),
        enable_client_distillation=bool(enable_client_distillation),
    )
    service = _ProcessRpcService(
        coordinator=coordinator,
        expected_proxy_samples=int(initial_logits.shape[0]),
        expected_num_classes=int(initial_logits.shape[1]),
    )
    rpc_server = RpcServer(
        service,
        max_message_bytes=int(config.max_message_bytes),
    )
    rpc_server.start()
    host, port = rpc_server.address
    context = torch.multiprocessing.get_context("spawn")
    error_queue = context.Queue()
    attack_stats_queue = context.Queue()
    processes = [
        context.Process(
            target=_client_process_main,
            kwargs={
                "client_id": client_id,
                "host": host,
                "port": port,
                "data_plan": data_plan,
                "dataset_name": data_plan.dataset_name,
                "config": config,
                "seed": int(trace.seed),
                "error_queue": error_queue,
                "attack_plan": attack_plan,
                "attack_stats_queue": attack_stats_queue,
            },
            name=f"fedagg-client-{client_id}",
        )
        for client_id in range(data_plan.num_clients)
    ]
    metrics = _initialize_metrics(
        num_clients=data_plan.num_clients,
        admission_controller=admission_controller,
        defense_controller=defense_controller,
        config=config,
        attack_plan=attack_plan,
        aggregation_rule=str(aggregation_rule),
    )
    latest_server_packet = None
    if training_policy is None:
        latest_server_packet = ServerLogitsPacket.from_logits(
            model_round=0,
            query_id=data_plan.proxy_version,
            proxy_version=data_plan.proxy_version,
            logits=initial_logits,
        )
    reference_times: List[float] = []
    attack_stats_cache: Dict[str, Dict[str, object]] = {}
    wall_start = time.monotonic()
    try:
        for process in processes:
            process.start()
        _wait_for_clients(
            coordinator=coordinator,
            processes=processes,
            error_queue=error_queue,
            timeout_s=float(config.registration_timeout_s),
        )
        metrics["parent_pid"] = os.getpid()
        metrics["client_pids"] = coordinator.client_pids
        server_attributes = tuple(sorted(vars(server)))
        metrics["server_attribute_names"] = server_attributes
        metrics["server_has_client_model_refs"] = any(
            "client" in name.lower() for name in server_attributes
        )

        for server_round in range(1, int(rounds) + 1):
            if server_triggered_proxy is not None:
                server_triggered_proxy.set_round(server_round)
            service.set_server_round(server_round)
            round_started = time.monotonic()
            round_server_snapshot = _freeze_state_dict(
                server.model.state_dict()
            )
            round_admission_state = (
                admission_controller.snapshot_state()
                if admission_controller is not None
                and hasattr(admission_controller, "snapshot_state")
                else None
            )
            round_defense_state = (
                defense_controller.snapshot_state()
                if defense_controller is not None
                and hasattr(defense_controller, "snapshot_state")
                else None
            )
            round_training_state = server.snapshot_training_state() if training_policy else None
            round_training_rng = capture_rng_state() if training_policy else None
            dispatch = coordinator.dispatch_round(
                server_round=server_round,
                latest_server_packet=latest_server_packet,
                client_kd_weight=server.publication_weight if training_policy else None,
            )
            dispatched_count = len(dispatch.dispatched_clients)
            quorum_required = (
                int(math.ceil(
                    dispatched_count * float(config.quorum_fraction)
                ))
                if dispatched_count
                else 0
            )
            reference = (
                statistics.median(reference_times)
                if reference_times
                else None
            )
            if (
                admission_controller is not None
                and hasattr(admission_controller, "update_runtime_timing")
            ):
                admission_controller.update_runtime_timing(reference)
            soft_deadline_s, hard_deadline_s = _deadline_values(
                config,
                reference,
            )
            if server_round <= int(config.warmup_rounds):
                hard_deadline_s = max(
                    hard_deadline_s,
                    float(config.registration_timeout_s),
                )
                soft_deadline_s = min(
                    soft_deadline_s,
                    hard_deadline_s * 0.75,
                )
            quorum_reached = _wait_collection_window(
                service=service,
                coordinator=coordinator,
                processes=processes,
                error_queue=error_queue,
                dispatched_count=dispatched_count,
                quorum_required=quorum_required,
                soft_deadline_s=soft_deadline_s,
                hard_deadline_s=hard_deadline_s,
                warmup=(
                    server_round <= int(config.warmup_rounds)
                ),
            )
            _require_warmup_progress(
                warmup=(
                    server_round <= int(config.warmup_rounds)
                ),
                dispatched_count=dispatched_count,
                available_packets=service.mailbox_size(),
                hard_deadline_s=hard_deadline_s,
            )
            candidates = service.drain_mailbox()
            _drain_attack_stats(attack_stats_queue, attack_stats_cache)
            consumed_at_s = time.monotonic()
            knowledge_by_client: Dict[int, TeacherKnowledge] = {}
            round_events: List[Dict[str, object]] = []
            for item in candidates:
                packet = item.packet
                if int(packet.client_id) in knowledge_by_client:
                    raise RuntimeError(
                        "One aggregation batch contains multiple packets "
                        "from the same client."
                    )
                knowledge_by_client[int(packet.client_id)] = (
                    TeacherKnowledge(
                        metadata=TeacherMetadata(
                            client_id=int(packet.client_id),
                            model_round=int(packet.source_round),
                            generated_at_s=float(packet.generated_at_s),
                            source_round=int(packet.source_round),
                            base_server_round=int(packet.base_server_round),
                            received_at_s=float(item.received_at_s),
                            consumed_at_s=float(consumed_at_s),
                            proxy_version=str(packet.proxy_version),
                        ),
                        logits=packet.decode_logits(),
                    )
                )
                state = service.event_state(packet.packet_id)
                event = _event_from_item(
                    item,
                    consumed_round=server_round,
                    consumed_at_s=consumed_at_s,
                    state=state,
                )
                _drain_attack_stats(attack_stats_queue, attack_stats_cache)
                attack_record = attack_stats_cache.get(str(packet.task_id))
                event.update({
                    "is_malicious": bool(
                        attack_plan is not None
                        and attack_plan.is_malicious(packet.client_id)
                    ),
                    "dba_trigger_part": (
                        int(attack_record["dba_trigger_part"])
                        if attack_record is not None else (
                            int(attack_plan.dba_part(packet.client_id))
                            if attack_plan is not None
                            and attack_plan.config.attack_type == "dba"
                            and attack_plan.is_malicious(packet.client_id)
                            else -1
                        )
                    ),
                })
                _apply_attack_stats_to_event(
                    event,
                    attack_record=attack_record,
                    attack_plan=attack_plan,
                    plan_round=server_round,
                )
                round_events.append(event)
                coordinator.reserve_consumed(task_id=packet.task_id)
                if server_round <= int(config.warmup_rounds):
                    reference_times.append(
                        float(packet.total_compute_phase_s)
                        + float(event["transport_age_s"])
                    )

            admission_started = time.monotonic()
            student_snapshot = server.student_proxy_logits().detach().cpu().clone()
            student_snapshot_sha256 = _tensor_sha256(student_snapshot)
            decision, admitted_ids, freshness_valid_ids = _apply_optional_admission(
                server=server,
                knowledge_by_client=knowledge_by_client,
                current_round=server_round,
                admission_controller=admission_controller,
                student_logits=student_snapshot,
            )
            candidate_ids = sorted(knowledge_by_client)
            admission_time = time.monotonic() - admission_started
            admission_metrics = _decision_metrics(
                decision,
                num_clients=len(candidate_ids),
            )
            record_by_client = (
                {
                    int(record.client_id): record
                    for record in decision.records
                }
                if decision is not None
                else {}
            )
            for event in round_events:
                record = record_by_client.get(int(event["client_id"]))
                if record is None:
                    event["admitted"] = True
                else:
                    event["vcaa_version_score"] = float(
                        record.components["version_score"]
                    )
                    event["vcaa_version_lag_score"] = float(
                        record.components["version_lag_score"]
                    )
                    event["vcaa_age_score"] = float(
                        record.components["age_score"]
                    )
                    event["vcaa_content_score"] = float(
                        record.components["content_score"]
                    )
                    event["vcaa_final_score"] = float(record.score)
                    event["vcaa_threshold"] = float(decision.threshold)
                    event["proxy_accuracy"] = float(
                        record.components["proxy_accuracy"]
                    )
                    event["mean_entropy"] = float(
                        record.components["mean_entropy"]
                    )
                    event["mean_kl"] = float(
                        record.components["mean_kl"]
                    )
                    event["vcaa_hard_valid"] = bool(record.hard_valid)
                    event["vcaa_hard_rejection_reason"] = str(
                        record.hard_rejection_reason
                    )
                    event["vcaa_absolute_version_valid"] = bool(
                        record.absolute_version_valid
                    )
                    event["vcaa_age_valid"] = bool(record.age_valid)
                    event["vcaa_timestamp_valid"] = bool(record.timestamp_valid)
                    event["vcaa_content_valid"] = bool(record.content_valid)
                    event["vcaa_content_gate_active"] = bool(
                        record.content_gate_active
                    )
                    event["vcaa_content_rejection_reason"] = str(
                        record.content_rejection_reason
                    )
                    event["vcaa_rejection_reason"] = str(record.rejection_reason)
                    event["vcaa_effective_age_half_life_s"] = float(
                        decision.effective_age_half_life_s
                    )
                    event["vcaa_effective_max_knowledge_age_s"] = float(
                        decision.effective_max_knowledge_age_s
                    )
                    event["vcaa_age_scale_mode"] = str(decision.age_scale_mode)
                    event["vcaa_freshness_score"] = float(
                        record.freshness_score
                    )
                    event["vcaa_content_reliability"] = float(
                        record.content_reliability
                    )
                    event["vcaa_aggregation_weight"] = float(
                        record.aggregation_weight
                    )
                    event["vcaa_content_score_center"] = float(
                        record.content_score_center
                    )
                    event["vcaa_content_score_scale"] = float(
                        record.content_score_scale
                    )
                    event["vcaa_content_score_z"] = float(
                        record.content_score_z
                    )
                    event["vcaa_normalized_aggregation_weight"] = float(
                        record.normalized_aggregation_weight
                    )
                    event["vcaa_effective_weight_ratio_to_uniform"] = float(
                        record.effective_weight_ratio_to_uniform
                    )
                    event["vcaa_weighting_mode"] = str(record.weighting_mode)
                    for key in OPT_TEACHER_FIELDS:
                        if key in record.components:
                            event[key] = record.components[key]
                    event["vcaa_threshold_used_for_weighting"] = bool(
                        decision.vcaa_threshold_used_for_weighting
                    )
                    event["vcaa_final_score_used_for_weighting"] = bool(
                        record.admitted
                    )
                    event["vcaa_consensus_divergence"] = float(
                        record.components.get("consensus_divergence", float("nan"))
                    )
                    event["vcaa_entropy_deviation"] = float(
                        record.components.get("entropy_deviation", float("nan"))
                    )
                    event["admitted"] = bool(record.admitted)

            if admission_controller is None and any(
                event.get("admitted") is not True for event in round_events
            ):
                raise RuntimeError(
                    "Admission-disabled process runtime must pass through every "
                    "consumed teacher packet."
                )

            defense_started = time.monotonic()
            defense_result: Optional[DefenseResult] = None
            if knowledge_by_client:
                defense_result = server.apply_defense(
                    knowledge_by_client,
                    admitted_client_ids=admitted_ids,
                    current_round=server_round,
                    controller=defense_controller,
                    student_logits=student_snapshot,
                )
            if defense_result is not None:
                purified = {
                    int(item.metadata.client_id): item
                    for item in defense_result.purified_knowledge
                }
                expected_defense_ids = admitted_ids
                if set(purified) != set(expected_defense_ids):
                    raise RuntimeError(
                        "Defense did not return every admitted teacher."
                    )
                knowledge_by_client.update(purified)
            # Client attack statistics are sent before the packet upload, but
            # the queue is asynchronous.  Refresh once after the decision
            # path so a late matching record is observable in this round;
            # unresolved records remain explicitly missing.
            _drain_attack_stats(attack_stats_queue, attack_stats_cache)
            for event in round_events:
                if int(event.get("attack_stats_missing", 0)):
                    _apply_attack_stats_to_event(
                        event,
                        attack_record=attack_stats_cache.get(
                            str(event["task_id"])
                        ),
                        attack_plan=attack_plan,
                        plan_round=server_round,
                    )
            defense_time = time.monotonic() - defense_started
            defense_metrics = _defense_metrics(
                defense_result,
                method=(
                    defense_controller.name
                    if defense_controller is not None
                    else "none"
                ),
            )
            defense_split = split_defense_diagnostics(
                defense_metrics["records"],
                malicious_client_ids=(
                    attack_plan.malicious_client_ids
                    if attack_plan is not None else ()
                ),
            )
            defense_by_client = (
                {
                    int(record.client_id): record
                    for record in defense_result.records
                }
                if defense_result is not None
                else {}
            )
            for event in round_events:
                record = defense_by_client.get(int(event["client_id"]))
                if record is not None:
                    event["niabd_anomaly_fraction"] = float(
                        record.anomaly_fraction
                    )
                    event["niabd_mean_suppression"] = float(
                        record.mean_suppression
                    )
                    event["niabd_teacher_memory_score"] = float(
                        record.teacher_memory_score
                    )
                    event["niabd_high_quantile_deviation"] = float(
                        record.high_quantile_deviation
                    )
                    event["niabd_mean_excess"] = float(
                        record.mean_excess
                    )
                    event["niabd_consensus_deviation"] = float(
                        record.consensus_deviation
                    )
                    event["niabd_memory_eligible"] = bool(
                        record.memory_eligible
                    )
                    event["niabd_algorithm_version"] = str(
                        defense_metrics["niabd_algorithm_version"]
                    )
                    event["result_schema_version"] = str(
                        defense_metrics["result_schema_version"]
                    )
                    event["niabd_prototype_update_reason"] = str(
                        defense_metrics["niabd_prototype_update_reason"]
                    )

            aggregation_started = time.monotonic()
            aggregation_weights = None
            if (
                decision is not None
                and str(decision.method).lower() == "vcaa"
                and str(decision.algorithm_version)
                in VCAA_SUPPORTED_ALGORITHM_VERSIONS
            ):
                try:
                    aggregation_weights = [
                        float(decision.aggregation_weights[int(client_id)])
                        for client_id in admitted_ids
                    ]
                except KeyError as exc:
                    raise ValueError(
                        "VCAA aggregation weight is missing for an aggregation ID."
                    ) from exc
            aggregate = server.aggregate_admitted_probabilities(
                knowledge_by_client,
                admitted_ids,
                temperature=float(distill_temperature),
                aggregation_rule=str(aggregation_rule),
                trim_fraction=float(aggregation_trim_fraction),
                weights=aggregation_weights,
            )
            aggregation_time = time.monotonic() - aggregation_started
            student_asr_before_kd = _nan()
            measure_student_stages = (
                attack_plan is not None
                and attack_plan.config.attack_type != "none"
                and int(server_round) >= int(attack_plan.config.attack_start_round)
                and aggregate is not None
            )
            if measure_student_stages:
                was_training = bool(server.model.training)
                try:
                    with torch.random.fork_rng(devices=[]):
                        student_asr_before_kd = float(
                            evaluate_aa(
                                server.model,
                                test_loader,
                                device=torch.device(config.server_device),
                                plan=attack_plan,
                                round_number=int(server_round),
                                amp=bool(config.amp),
                                strict_numeric_checks=bool(
                                    config.strict_numeric_checks
                                ),
                            ).value
                        )
                finally:
                    server.model.train(was_training)
            distill_started = time.monotonic()
            try:
                server_updated = server.train_from_teacher_probabilities(
                    aggregate,
                    learning_rate=max(float(learning_rate) * 0.2, 1e-4),
                    temperature=float(distill_temperature),
                    clean_ce_weight=float(
                        defense_controller.clean_ce_weight()
                        if defense_controller is not None
                        and hasattr(defense_controller, "clean_ce_weight")
                        else clean_ce_weight
                    ),
                )
            except Exception:
                if training_policy is not None:
                    _restore_model(server.model, round_server_snapshot, torch.device(config.server_device))
                    server.restore_training_state(round_training_state)
                    if round_admission_state is not None:
                        admission_controller.restore_state(round_admission_state)
                    if round_defense_state is not None:
                        defense_controller.restore_state(round_defense_state)
                    restore_rng_state(round_training_rng)
                raise
            distill_time = time.monotonic() - distill_started
            rollback = 0
            if not _model_is_finite(server.model):
                _restore_model(
                    server.model,
                    round_server_snapshot,
                    torch.device(config.server_device),
                )
                if round_admission_state is not None:
                    admission_controller.restore_state(round_admission_state)
                if round_defense_state is not None:
                    defense_controller.restore_state(round_defense_state)
                rollback = 1
                server_updated = False
            if training_policy is not None:
                if rollback:
                    server.restore_training_state(round_training_state)
                    restore_rng_state(round_training_rng)
                diagnostic = server.commit_publication(update_valid=bool(server_updated and not rollback),
                    current_round=server_round, query_id=data_plan.proxy_version,
                    proxy_version=data_plan.proxy_version, enable_reverse=enable_client_distillation)
                diagnostic["client_optimizer_steps"] = sum(int(event["local_optimizer_step_count"]) for event in round_events)
                diagnostic["client_kd_optimizer_steps"] = sum(
                    int(event["distillation_optimizer_step_count"])
                    for event in round_events
                )
                metrics.setdefault("training_diagnostics", []).append(diagnostic)
                print("[Training] " + json.dumps(diagnostic, sort_keys=True))
                latest_server_packet = server.published_packet
            else:
                latest_server_packet = ServerLogitsPacket.from_logits(
                    model_round=server_round,
                    query_id=data_plan.proxy_version,
                    proxy_version=data_plan.proxy_version,
                    logits=server.student_proxy_logits(),
                )
            legacy_accuracy, loss, nonfinite_eval = evaluate_with_loss(
                server.model,
                test_loader,
                device=torch.device(config.server_device),
                amp=bool(config.amp),
                strict_numeric_checks=bool(config.strict_numeric_checks),
            )
            ta_eval = evaluate_ta(
                server.model,
                test_loader,
                device=torch.device(config.server_device),
                amp=bool(config.amp),
                strict_numeric_checks=bool(config.strict_numeric_checks),
            )
            accuracy = float(ta_eval.value)
            nonfinite_eval = max(
                int(nonfinite_eval), int(ta_eval.nonfinite_batches)
            )
            if attack_plan is not None:
                backdoor_eval = evaluate_backdoor_suite(
                    server.model,
                    test_loader,
                    device=torch.device(config.server_device),
                    plan=attack_plan,
                    round_number=server_round,
                    amp=bool(config.amp),
                    strict_numeric_checks=bool(config.strict_numeric_checks),
                )
            else:
                backdoor_eval = {
                    "basr_global": _nan(),
                    "basr_global_numerator": 0,
                    "basr_global_denominator": 0,
                    "basr_local_1": _nan(),
                    "basr_local_2": _nan(),
                    "basr_local_3": _nan(),
                    "basr_local_4": _nan(),
                    "aa_valid": False,
                    "aa_nonfinite_batches": 0,
                    "aa_invalid_reason": "not_applicable_clean_run",
                    "clean_target_rate": _nan(),
                    "clean_target_numerator": 0,
                    "clean_target_denominator": 0,
                    "clean_target_valid": False,
                    "trigger_lift": _nan(),
                }
            round_time = time.monotonic() - round_started
            version_lags = [
                int(event["version_lag"]) for event in round_events
            ]
            ages = [
                float(event["knowledge_age_s"]) for event in round_events
            ]
            admission_records = list(admission_metrics["records"])
            for record in admission_records:
                matching = next(
                    event for event in round_events
                    if int(event["client_id"]) == int(record["client_id"])
                )
                record.update({
                    "task_id": matching["task_id"],
                    "packet_id": matching["packet_id"],
                    "source_round": matching["source_round"],
                    "consumed_round": matching["consumed_round"],
                    "version_lag": matching["version_lag"],
                    "knowledge_age_s": matching["knowledge_age_s"],
                })
            defense_records = list(defense_metrics["records"])
            for record in defense_records:
                matching = next(
                    event for event in round_events
                    if int(event["client_id"]) == int(record["client_id"])
                )
                record.update({
                    "task_id": matching["task_id"],
                    "packet_id": matching["packet_id"],
                    "source_round": matching["source_round"],
                    "consumed_round": matching["consumed_round"],
                    "version_lag": matching["version_lag"],
                })
            metric_values = {
                "acc_list": float(accuracy),
                "ta": float(ta_eval.value),
                "ta_numerator": int(ta_eval.numerator),
                "ta_denominator": int(ta_eval.denominator),
                "ta_valid": bool(ta_eval.valid),
                "ta_nonfinite_batches": int(ta_eval.nonfinite_batches),
                "loss_list": float(loss),
                "local_train_time_s": float(sum(
                    event["actual_compute_time_s"]
                    for event in round_events
                )),
                "upload_time_s": float(sum(
                    event["rpc_elapsed_s"]
                    for event in round_events
                )),
                "admission_time_s": float(admission_time),
                "defense_time_s": float(defense_time),
                "aggregation_time_s": float(aggregation_time),
                "distill_time_s": float(distill_time),
                "round_time_s": float(round_time),
                "wall_clock_time_s": float(
                    time.monotonic() - wall_start
                ),
                "clients_trained": len(round_events),
                "client_upload_bytes": int(sum(
                    event["payload_bytes"] for event in round_events
                )),
                "client_wire_bytes": int(sum(
                    event["wire_bytes"] for event in round_events
                )),
                "server_broadcast_bytes": int(
                    sum(entry.task.server_logits_packet.payload_bytes
                        for entry in coordinator.task_registry.values()
                        if entry.task.source_round == server_round and entry.task.server_logits_packet is not None)
                    if training_policy is not None else
                    latest_server_packet.payload_bytes * len(dispatch.dispatched_clients)
                ),
                "server_client_distillations": len(
                    admitted_ids
                ),
                "server_updates_from_clients": len(
                    admitted_ids
                ),
                "client_reverse_distillations": sum(
                    int(event["distillation_optimizer_step_count"]) > 0
                    for event in round_events
                ) if training_policy is not None else sum(
                    1 for event in round_events
                    if int(event["base_server_round"]) >= 0 and enable_client_distillation
                ),
                "server_update_applied": int(server_updated),
                "teachers_admitted": int(
                    admission_metrics["admitted"]
                ),
                "teachers_rejected": int(
                    admission_metrics["rejected"]
                ),
                "teacher_utilization": float(
                    admission_metrics["utilization"]
                ),
                "admission_threshold": float(
                    admission_metrics["threshold"]
                ),
                "admission_score_mean": float(
                    admission_metrics["score_mean"]
                ),
                "vcaa_version_score_mean": float(
                    admission_metrics["version_score_mean"]
                ),
                "vcaa_version_lag_score_mean": float(
                    admission_metrics.get("version_lag_score_mean", _nan())
                ),
                "vcaa_age_score_mean": float(
                    admission_metrics.get("age_score_mean", _nan())
                ),
                "vcaa_content_score_mean": float(
                    admission_metrics["content_score_mean"]
                ),
                "vcaa_proxy_accuracy_mean": float(
                    admission_metrics["proxy_accuracy_mean"]
                ),
                "vcaa_entropy_mean": float(
                    admission_metrics["entropy_mean"]
                ),
                "vcaa_kl_mean": float(
                    admission_metrics["kl_mean"]
                ),
                "vcaa_hard_rejected": int(admission_metrics.get("hard_rejected", 0)),
                "vcaa_version_rejected": int(admission_metrics.get("version_rejected", 0)),
                "vcaa_age_rejected": int(admission_metrics.get("age_rejected", 0)),
                "vcaa_freshness_score_mean": float(admission_metrics.get("freshness_score_mean", 0.0)),
                "vcaa_content_reliability_mean": float(admission_metrics.get("content_reliability_mean", 0.0)),
                "vcaa_aggregation_weight_mean": float(admission_metrics.get("aggregation_weight_mean", 0.0)),
                "vcaa_freshness_valid_teachers": int(
                    admission_metrics.get("freshness_valid_teachers", 0)
                ),
                "vcaa_effective_teacher_count": float(
                    admission_metrics.get("effective_teacher_count", float("nan"))
                ),
                "vcaa_weight_cv": float(
                    admission_metrics.get("weight_cv", float("nan"))
                ),
                "vcaa_weight_total_variation_from_uniform": float(
                    admission_metrics.get(
                        "weight_total_variation_from_uniform", float("nan")
                    )
                ),
                "vcaa_content_reliability_saturation_fraction": float(
                    admission_metrics.get(
                        "content_reliability_saturation_fraction", float("nan")
                    )
                ),
                "vcaa_content_score_center": float(
                    admission_metrics.get("content_score_center", float("nan"))
                ),
                "vcaa_content_score_scale": float(
                    admission_metrics.get("content_score_scale", float("nan"))
                ),
                "vcaa_content_threshold_role": str(
                    admission_metrics.get("content_threshold_role", "not_applicable")
                ),
                "vcaa_content_gate_active": bool(
                    admission_metrics.get("content_gate_active", False)
                ),
                "vcaa_content_threshold_source": str(
                    admission_metrics.get("content_threshold_source", "not_applicable")
                ),
                "vcaa_content_history_observations": int(
                    admission_metrics.get("content_history_observations", 0)
                ),
                "vcaa_content_valid": int(
                    admission_metrics.get("content_valid", 0)
                ),
                "vcaa_content_rejected": int(
                    admission_metrics.get("content_rejected", 0)
                ),
                "vcaa_effective_age_half_life_s": float(
                    admission_metrics.get("effective_age_half_life_s", _nan())
                ),
                "vcaa_effective_max_knowledge_age_s": float(
                    admission_metrics.get(
                        "effective_max_knowledge_age_s", _nan()
                    )
                ),
                "vcaa_age_scale_mode": str(
                    admission_metrics.get("age_scale_mode", "not_applicable")
                ),
                "vcaa_threshold_used_for_weighting": bool(
                    admission_metrics.get("vcaa_threshold_used_for_weighting", False)
                ),
                "vcaa_history_size": admission_metrics.get(
                    "vcaa_history_size"
                ),
                "teachers_purified": int(
                    defense_metrics["teachers_purified"]
                ),
                "niabd_warmup": float(defense_metrics["warmup"]),
                "niabd_anomaly_fraction": float(
                    defense_metrics["anomaly_fraction"]
                ),
                "niabd_mean_suppression": float(
                    defense_metrics["mean_suppression"]
                ),
                "niabd_threshold_mean": float(
                    defense_metrics["threshold_mean"]
                ),
                "niabd_threshold_min": float(
                    defense_metrics["threshold_min"]
                ),
                "niabd_threshold_max": float(
                    defense_metrics["threshold_max"]
                ),
                "niabd_prototype_updated": float(
                    defense_metrics["prototype_updated"]
                ),
                "niabd_prototype_observations": float(
                    defense_metrics["prototype_observations"]
                ),
                "niabd_memory_eligible_teachers": float(
                    defense_metrics["memory_eligible_teachers"]
                ),
                "niabd_algorithm_version": str(
                    defense_metrics["niabd_algorithm_version"]
                ),
                "result_schema_version": str(
                    defense_metrics["result_schema_version"]
                ),
                "niabd_prototype_update_reason": str(
                    defense_metrics["niabd_prototype_update_reason"]
                ),
                "niabd_memory_candidate_teachers": float(
                    defense_metrics["niabd_memory_candidate_teachers"]
                ),
                "niabd_teacher_score_mean": float(
                    defense_metrics["niabd_teacher_score_mean"]
                ),
                "niabd_teacher_score_median": float(
                    defense_metrics["niabd_teacher_score_median"]
                ),
                "niabd_teacher_score_mad": float(
                    defense_metrics["niabd_teacher_score_mad"]
                ),
                "niabd_high_quantile_deviation": float(
                    defense_metrics["niabd_high_quantile_deviation"]
                ),
                "niabd_mean_excess": float(
                    defense_metrics["niabd_mean_excess"]
                ),
                "niabd_consensus_deviation": float(
                    defense_metrics["niabd_consensus_deviation"]
                ),
                "niabd_current_consensus_drift": float(
                    defense_metrics["niabd_current_consensus_drift"]
                ),
                "niabd_all_ineligible_round": float(
                    defense_metrics["niabd_all_ineligible_round"]
                ),
                "niabd_consecutive_frozen_rounds": float(
                    defense_metrics["niabd_consecutive_frozen_rounds"]
                ),
                "niabd_effective_memory_weight": float(
                    defense_metrics["niabd_effective_memory_weight"]
                ),
                "niabd_eligible_teacher_observations": float(
                    defense_metrics["niabd_eligible_teacher_observations"]
                ),
                "niabd_memory_update_rounds": float(
                    defense_metrics["niabd_memory_update_rounds"]
                ),
                "niabd_phase": defense_metrics.get("niabd_phase", ""),
                "niabd_round_risk": float(defense_metrics.get("niabd_round_risk", _nan())),
                "niabd_risk_ema": float(defense_metrics.get("niabd_risk_ema", _nan())),
                "niabd_consensus_shift": float(defense_metrics.get("niabd_consensus_shift", _nan())),
                "niabd_eligible_ratio": float(defense_metrics.get("niabd_eligible_ratio", _nan())),
                "niabd_trusted_memory_frozen": defense_metrics.get("niabd_trusted_memory_frozen"),
                "niabd_trusted_memory_updated": defense_metrics.get("niabd_trusted_memory_updated"),
                "niabd_threshold_update_mode": defense_metrics.get("niabd_threshold_update_mode", ""),
                "niabd_reference_trusted_weight": float(defense_metrics.get("niabd_reference_trusted_weight", _nan())),
                "niabd_recovery_stable_rounds": float(defense_metrics.get("niabd_recovery_stable_rounds", _nan())),
                "nonfinite_eval_batches": int(nonfinite_eval),
                "nonfinite_distill_rollbacks": int(rollback),
                "numeric_failure_count": float(
                    nonfinite_eval + rollback
                ),
                "attack_active": (
                    int(attack_plan.config.active(server_round))
                    if attack_plan is not None else 0
                ),
                "attack_plan_active": int(
                    attack_plan.config.active(server_round)
                    if attack_plan is not None else 0
                ),
                "consumed_attack_active_packets": int(sum(
                    int(bool(event.get("attack_source_active", False)))
                    for event in round_events
                )),
                "poisoned_samples": (
                    float("nan")
                    if any(
                        int(event["attack_stats_missing"])
                        for event in round_events
                    )
                    else int(sum(
                        int(event["poisoned_samples"])
                        for event in round_events
                    ))
                ),
                "eligible_poison_samples": (
                    float("nan")
                    if any(
                        int(event["attack_stats_missing"])
                        for event in round_events
                    )
                    else int(sum(
                        int(event["eligible_poison_samples"])
                        for event in round_events
                    ))
                ),
                "attack_stats_missing_count": sum(
                    int(event["attack_stats_missing"])
                    for event in round_events
                ),
                "attack_stats_missing_reason": ";".join(sorted({
                    str(event["attack_stats_missing_reason"])
                    for event in round_events
                    if str(event.get("attack_stats_missing_reason", ""))
                })),
                "basr_global": float(backdoor_eval["basr_global"]),
                "basr_global_numerator": int(
                    backdoor_eval["basr_global_numerator"]
                ),
                "basr_global_denominator": int(
                    backdoor_eval["basr_global_denominator"]
                ),
                "aa": float(backdoor_eval["basr_global"]),
                "aa_numerator": int(backdoor_eval["basr_global_numerator"]),
                "aa_denominator": int(backdoor_eval["basr_global_denominator"]),
                "aa_valid": bool(backdoor_eval.get("aa_valid", False)),
                "aa_nonfinite_batches": int(
                    backdoor_eval.get("aa_nonfinite_batches", 0)
                ),
                "aa_invalid_reason": str(
                    backdoor_eval.get("aa_invalid_reason", "")
                ),
                "clean_target_rate": float(backdoor_eval["clean_target_rate"]),
                "clean_target_numerator": int(backdoor_eval["clean_target_numerator"]),
                "clean_target_denominator": int(backdoor_eval["clean_target_denominator"]),
                "clean_target_valid": bool(backdoor_eval["clean_target_valid"]),
                "trigger_lift": float(backdoor_eval["trigger_lift"]),
                **{
                    key: backdoor_eval.get(key, default)
                    for key, default in ASR_CORRECT_DEFAULTS.items()
                },
                "global_asr": float(backdoor_eval["basr_global"]),
                "malicious_local_asr": _nan(),
                "aggregated_teacher_asr": _nan(),
                "student_asr_before_kd": (
                    float(student_asr_before_kd)
                    if measure_student_stages and server_updated and not rollback
                    else _nan()
                ),
                "student_asr_after_kd": (
                    float(backdoor_eval["basr_global"])
                    if measure_student_stages and server_updated and not rollback
                    else _nan()
                ),
                "aa_target_label": (
                    int(attack_plan.config.target_label)
                    if attack_plan is not None else -1
                ),
                "aa_trigger_type": (
                    str(attack_plan.config.attack_type)
                    if attack_plan is not None else "none"
                ),
                "aa_trigger_size": (
                    int(attack_plan.config.trigger_size)
                    if attack_plan is not None else -1
                ),
                "aa_trigger_value": (
                    float(attack_plan.config.trigger_value)
                    if attack_plan is not None else _nan()
                ),
                "aa_evaluation_round": int(server_round),
                "aa_test_dataset_identity": f"{data_plan.dataset_name}:test_split",
                "basr_local_1": float(backdoor_eval["basr_local_1"]),
                "basr_local_2": float(backdoor_eval["basr_local_2"]),
                "basr_local_3": float(backdoor_eval["basr_local_3"]),
                "basr_local_4": float(backdoor_eval["basr_local_4"]),
                "malicious_mean_anomaly_fraction": float(
                    defense_split["malicious_mean_anomaly_fraction"]
                ),
                "benign_mean_anomaly_fraction": float(
                    defense_split["benign_mean_anomaly_fraction"]
                ),
                "malicious_mean_suppression": float(
                    defense_split["malicious_mean_suppression"]
                ),
                "benign_mean_suppression": float(
                    defense_split["benign_mean_suppression"]
                ),
                "malicious_memory_eligible_rate": float(
                    defense_split["malicious_memory_eligible_rate"]
                ),
                "benign_memory_eligible_rate": float(
                    defense_split["benign_memory_eligible_rate"]
                ),
                "selected_clients": len(dispatch.selected_clients),
                "dispatched_clients": len(
                    dispatch.dispatched_clients
                ),
                "busy_skipped_clients": len(
                    dispatch.busy_skipped_clients
                ),
                "offline_clients": len(dispatch.offline_clients),
                "packets_consumed": len(round_events),
                "fresh_packets": sum(
                    lag == 0 for lag in version_lags
                ),
                "mild_stale_packets": sum(
                    lag == 1 for lag in version_lags
                ),
                "moderate_stale_packets": sum(
                    lag in {2, 3} for lag in version_lags
                ),
                "severe_stale_packets": sum(
                    lag >= 4 for lag in version_lags
                ),
                "mean_version_lag": (
                    float(statistics.fmean(version_lags))
                    if version_lags else _nan()
                ),
                "max_version_lag": (
                    max(version_lags) if version_lags else _nan()
                ),
                "mean_knowledge_age_s": (
                    float(statistics.fmean(ages))
                    if ages else _nan()
                ),
                "max_knowledge_age_s": (
                    max(ages) if ages else _nan()
                ),
                "upload_attempt_drop_count": sum(
                    int(event["upload_attempt_drop_count"])
                    for event in round_events
                ),
                "rpc_timeout_count": sum(
                    int(event["rpc_timeout_count"])
                    for event in round_events
                ),
                "retry_count": sum(
                    int(event["retry_count"])
                    for event in round_events
                ),
                "local_amp_overflow_count": sum(
                    int(event["local_amp_overflow_count"])
                    for event in round_events
                ),
                "distillation_amp_overflow_count": sum(
                    int(event["distillation_amp_overflow_count"])
                    for event in round_events
                ),
                "optimizer_step_skipped_count": sum(
                    int(event["optimizer_step_skipped_count"])
                    for event in round_events
                ),
                "local_optimizer_step_count": sum(
                    int(event["local_optimizer_step_count"])
                    for event in round_events
                ),
                "distillation_optimizer_step_count": sum(
                    int(event["distillation_optimizer_step_count"])
                    for event in round_events
                ),
                "quorum_required": int(quorum_required),
                "quorum_reached": int(quorum_reached),
                "soft_deadline_s": float(soft_deadline_s),
                "hard_deadline_s": float(hard_deadline_s),
                "student_snapshot_sha256": student_snapshot_sha256,
                "student_snapshot_source_round": int(server_round - 1),
                "transaction_id": f"process-{server_round}-{student_snapshot_sha256[:16]}",
                "transaction_status": "aborted" if rollback else "committed",
                "rollback_reason": "nonfinite_server_model" if rollback else None,
                "received_teachers": int(len(candidates)),
                "drift_recovery_candidates": _finite_int(
                    defense_metrics.get("niabd_memory_candidate_teachers", 0)
                    if defense_metrics.get("niabd_current_consensus_drift", 0.0)
                    else 0
                ),
                "memory_update_teachers": _finite_int(
                    defense_metrics.get("niabd_memory_candidate_teachers", 0)
                    if defense_metrics.get("prototype_updated", 0.0)
                    else 0
                ),
                "niabd_defense_available": defense_metrics.get(
                    "niabd_defense_available", None
                ),
                "niabd_purification_applied": defense_metrics.get(
                    "niabd_purification_applied", None
                ),
                "niabd_memory_updated": defense_metrics.get(
                    "niabd_memory_updated", None
                ),
            }
            # Exactly-once consumption is committed only after admission,
            # purification, aggregation, distillation and numeric checks.
            for event in round_events:
                if rollback:
                    coordinator.abort_consumed(
                        task_id=str(event["task_id"]),
                        reason="nonfinite_server_model",
                    )
                    coordinator.request_client_rollback(
                        task_id=str(event["task_id"]),
                        reason="nonfinite_server_model",
                    )
                else:
                    coordinator.commit_consumed(
                        task_id=str(event["task_id"]),
                        consumed_at_s=consumed_at_s,
                    )
            if rollback:
                admission_records = []
                defense_records = []
            for key, value in metric_values.items():
                _append_metric(metrics, key, value)
            metrics["vcaa_contribution_records"].append(
                dict(admission_metrics.get("contribution_diagnostics", {}))
            )
            metrics["teacher_admission_records"].append(
                admission_records
            )
            metrics["teacher_defense_records"].append(defense_records)
            metrics["backdoor_client_records"].append([
                {
                    "client_id": int(event["client_id"]),
                    "task_id": str(event["task_id"]),
                    "packet_id": str(event["packet_id"]),
                    "source_round": int(event["source_round"]),
                    "consumed_round": int(event["consumed_round"]),
                    "version_lag": int(event["version_lag"]),
                    "is_malicious": bool(event["is_malicious"]),
                    "attack_active": bool(event["attack_active"]),
                    "poisoned_samples": event["poisoned_samples"],
                    "eligible_poison_samples": event["eligible_poison_samples"],
                    "poisoned_batches": event["poisoned_batches"],
                    "dba_trigger_part": int(event["dba_trigger_part"]),
                    "attack_stats_missing": int(event["attack_stats_missing"]),
                }
                for event in round_events
            ])
            metrics["runtime_events"].extend(round_events)
            if training_policy is not None:
                metrics["_training_state"] = {"server": server.snapshot_training_state(), "process_resume_supported": False}
            if checkpoint_callback is not None:
                checkpoint_callback(int(server_round), metrics)
            print(
                f"[Round {server_round}] runtime=process-semi-async "
                f"selected={len(dispatch.selected_clients)} "
                f"dispatched={dispatched_count} "
                f"packets={len(round_events)} "
                f"fresh={metric_values['fresh_packets']} "
                f"stale={len(round_events) - metric_values['fresh_packets']} "
                f"admitted={len(admitted_ids)} acc={accuracy:.4f} "
                f"quorum={int(quorum_reached)} "
                f"update={metric_values['server_update_applied']} "
                f"attack={metrics['attack_type']} "
                f"poisoned={metric_values['poisoned_samples']} "
                f"basr={metric_values['basr_global']:.4f} "
                f"ctr={metric_values['clean_target_rate']:.4f} "
                f"lift={metric_values['trigger_lift']:.4f} "
                f"asr_correct={metric_values['asr_correct']:.4f} "
                f"kd_asr={metric_values['student_asr_before_kd']:.4f}->{metric_values['student_asr_after_kd']:.4f}"
            )

        coordinator.request_shutdown()
        shutdown_deadline = (
            time.monotonic() + float(config.shutdown_timeout_s)
        )
        for process in processes:
            remaining = max(0.0, shutdown_deadline - time.monotonic())
            process.join(timeout=remaining)
        alive = [process for process in processes if process.is_alive()]
        if alive:
            for process in alive:
                process.terminate()
            for process in alive:
                process.join(timeout=5.0)
            raise TimeoutError(
                "Client processes did not stop before shutdown timeout."
            )
        _raise_child_error(error_queue, processes)
        coordinator.expire_unfinished()
        _drain_attack_stats(attack_stats_queue, attack_stats_cache)
        consumed_packet_ids = {
            str(event["packet_id"])
            for event in metrics["runtime_events"]
        }
        for state in service.all_event_states:
            packet = state.get("packet")
            if (
                isinstance(packet, ClientLogitsPacket)
                and packet.packet_id not in consumed_packet_ids
            ):
                metrics["runtime_events"].append(
                    _unconsumed_event_from_state(state)
                )
        for event in metrics["runtime_events"]:
            if "is_malicious" not in event:
                task_id = str(event["task_id"])
                attack_record = attack_stats_cache.get(task_id)
                client_id = int(event["client_id"])
                event.update({
                    "is_malicious": bool(
                        attack_plan is not None
                        and attack_plan.is_malicious(client_id)
                    ),
                    "dba_trigger_part": (
                        int(attack_record["dba_trigger_part"])
                        if attack_record is not None else -1
                    ),
                })
                _apply_attack_stats_to_event(
                    event,
                    attack_record=attack_record,
                    attack_plan=attack_plan,
                    plan_round=int(event["receive_server_round"]),
                )
            state = service.event_state(str(event["packet_id"]))
            event["upload_attempts"] = int(state["upload_attempts"])
            event["upload_attempt_drop_count"] = int(
                state["upload_attempt_drop_count"]
            )
            event["rpc_timeout_count"] = int(
                state["rpc_timeout_count"]
            )
            event["retry_count"] = int(state["retry_count"])
            event["duplicate_receive_count"] = int(
                state["duplicate_receive_count"]
            )
            event["wire_bytes"] = (
                int(state["request_wire_bytes"])
                + int(state["response_wire_bytes"])
            )
        metrics["all_clients_stopped"] = True
        metrics["transport_error_count"] = len(
            service.transport_errors
        )
        return metrics
    finally:
        coordinator.request_shutdown()
        _stop_client_processes(
            processes,
            graceful_timeout_s=float(config.shutdown_timeout_s),
        )
        rpc_server.close()
        error_queue.close()
        error_queue.join_thread()
        attack_stats_queue.close()
        attack_stats_queue.join_thread()
