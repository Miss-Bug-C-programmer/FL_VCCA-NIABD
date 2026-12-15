"""Small, read-only server snapshots for paired post-training studies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from checkpointing import save_checkpoint_atomic


def _initial_hash(models) -> str:
    digest = hashlib.sha256()
    for i, model in enumerate(models):
        for key, value in model.state_dict().items():
            tensor = value.detach().contiguous().cpu().numpy()
            digest.update(str((i, key, tensor.dtype, tensor.shape)).encode())
            digest.update(tensor.tobytes())
    return digest.hexdigest()


def snapshot_callback(*, callback, outdir, selected, model, clients, loaders,
                      plan, manifest, uid):
    """Record matching evidence before training. Always preserve the base callback."""
    folder = Path(outdir) / "students"
    folder.mkdir(parents=True, exist_ok=True)
    splits = [list(loader.dataset.indices) for loader in [*loaders["client"], loaders["proxy"]]]
    record = {
        "run_uid": uid,
        "plan_id": plan.identity,
        "manifest_sha256": manifest["manifest_sha256"],
        "initial_models_sha256": _initial_hash([model, *clients]),
        "split_sha256": hashlib.sha256(json.dumps(splits).encode()).hexdigest(),
        "snapshots": {},
    }

    def save(number: int, metrics: dict) -> None:
        if callback is not None:
            callback(number, metrics)
        if number not in selected:
            return
        payload = {
            "run_uid": uid, "plan_id": plan.identity, "round": number,
            "state_dict": {k: t.detach().cpu() for k, t in model.state_dict().items()},
        }
        digest = save_checkpoint_atomic(payload, folder / f"R{number}.pt")
        record["snapshots"][str(number)] = digest
        tmp = folder / "index.tmp"
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        tmp.replace(folder / "index.json")

    return save
