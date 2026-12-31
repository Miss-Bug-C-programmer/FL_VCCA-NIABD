#!/usr/bin/env bash
set -euo pipefail
SESSION="fedkind_e1_e7_200r"
WORKDIR="/home/featurize/work/FedKIND_Edge_Study_R1"
OUTROOT="$WORKDIR/results_ch5_e1_e7_200r_20261231"
LOG="$OUTROOT/queue.log"
PY="/home/featurize/work/trisatflow-ieee/.trisat/bin/python"

cmd="${1:-start}"
case "$cmd" in
  start)
    mkdir -p "$OUTROOT"
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "tmux session '$SESSION' is already running."
      tmux ls
      exit 0
    fi
    tmux new-session -d -s "$SESSION" -c "$WORKDIR" \
      "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID; $PY -u $WORKDIR/run_ch5_e1_e7_queue.py 2>&1 | tee -a $LOG"
    echo "Started detached tmux session '$SESSION'. Log: $LOG"
    ;;
  status)
    tmux ls 2>/dev/null || echo "No tmux sessions running."
    echo "--- GPU ---"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
    echo "--- Completed jobs ---"
    find "$OUTROOT" -name complete.json 2>/dev/null | wc -l
    echo "--- Queue log tail ---"
    tail -n 20 "$LOG" 2>/dev/null || true
    ;;
  log)
    tail -f "$LOG"
    ;;
  attach)
    exec tmux attach -t "$SESSION"
    ;;
  *)
    echo "Usage: bash start_ch5_tmux.sh {start|status|log|attach}"
    exit 1
    ;;
esac
