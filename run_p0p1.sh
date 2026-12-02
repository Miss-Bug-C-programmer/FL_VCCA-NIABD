#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-${SCRIPT_DIR}}"
cd -- "${REPO_ROOT}"
[[ -f paper_build_manifest.json && -f experiment_runner.py ]] || { echo 'First build the full source ZIP and extract it, or use REPO_ROOT pointing to the patched copy.' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" PYTHONUNBUFFERED=1
PYTHON="${PYTHON:-python}"
if [[ -n "${VENV:-}" ]]; then source "${VENV}/bin/activate"; fi
exec "${PYTHON}" -m paper_experiments.run_matrix "$@"
