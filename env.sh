# Source this file before invoking any module directly.
export FW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FW_ENV="${FW_ENV:-$FW_ROOT/.venv}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$FW_ENV/bin:$CUDA_HOME/bin:$PATH"
export FW_VENDOR="${FW_VENDOR:-$FW_ROOT/vendor}"
export FW_WEIGHTS="${FW_WEIGHTS:-$FW_ROOT/weights}"
export LHM_ROOT="$FW_VENDOR/LHM"
export PYTHONPATH="$FW_ROOT:$LHM_ROOT:$LHM_ROOT/engine/pose_estimation:$FW_VENDOR/sapiens2:${PYTHONPATH:-}"
export MAX_JOBS="${MAX_JOBS:-10}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=2
export TORCH_COMPILE_DISABLE=1
