#!/usr/bin/env bash
# Start the local Isaac Sim installation without changing the user’s shell.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
py="${FMB_PYTHON:-$HOME/anaconda3/envs/env_isaaclab_2/bin/python}"
if [[ ! -x "$py" ]]; then
    echo "未找到 Isaac Sim 的 Python。请将 FMB_PYTHON 设为该解释器的完整路径。" >&2
    exit 2
fi
export PATH="$(dirname "$py"):$PATH"
export ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
# Original CPU physics instructions mask all devices. The viewer needs RTX.
if [[ "${CUDA_VISIBLE_DEVICES+x}" == x && -z "$CUDA_VISIBLE_DEVICES" ]]; then
    unset CUDA_VISIBLE_DEVICES
fi
exec "$py" -B -u "$here/view.py" "$@"
