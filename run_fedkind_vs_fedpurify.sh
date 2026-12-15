#!/usr/bin/env bash
# E8 | v5 同步异构设置。将脚本与 purify_study.py 放在同一项目目录。
# 首次检查  bash run_fedkind_vs_fedpurify.sh --dry-run
# 数据路径  bash run_fedkind_vs_fedpurify.sh --dataset /path/to/dataset
# 复现小规模 CIFAR-10 验证  bash run_fedkind_vs_fedpurify.sh --scale pilot --dataset ./dataset
# 无数据测试  bash run_fedkind_vs_fedpurify.sh --scale smoke
# R21-50 逐快照净化  bash run_fedkind_vs_fedpurify.sh --window
# 完整配置与输出解释见 FEDPURIFY_E8.md。脚本保留所有比较方向。
set -Eeuo pipefail
cd "${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
if [[ -n "${VENV_ACTIVATE:-}" ]]; then source "$VENV_ACTIVATE"; fi
if [[ ! -f purify_study.py ]]; then
    echo "请在完整 E8 代码包的 FL_VCCA-NIABD 目录运行，或设置 REPO_DIR。" >&2
    exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONHASHSEED=0
# 默认参数与 purify_study.py 的 formal 相同。可通过命令行选择其他规模或配置。
if [[ "$#" -eq 0 ]]; then
    set -- --scale formal --dataset ./dataset --device cuda \
        --attacks badnets dba blend dynamic --seeds 2 10 20 \
        --profiles code --ta-margin-pp 1.0 --out results_E8_formal
fi
exec "${PYTHON:-python}" -u purify_study.py "$@"
