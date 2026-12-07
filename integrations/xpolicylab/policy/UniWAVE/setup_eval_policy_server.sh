#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 9 ]] || { echo "Usage: $0 bench task checkpoint robot ee seed gpu policy_env port [host]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
activate_policy_env "$8"
check_xpl_origin --uniwave
extra=()
[[ -z "${UNIWAVE_CONFIG:-}" ]] || extra+=("model_config_path=${UNIWAVE_CONFIG}")
[[ -z "${UNIWAVE_CHECKPOINT:-}" ]] || extra+=("checkpoint_path=${UNIWAVE_CHECKPOINT}")
[[ -z "${UNIWAVE_MODEL_ROOT:-}" ]] || extra+=("model_root=${UNIWAVE_MODEL_ROOT}")
[[ -z "${UNIWAVE_MODEL_ID:-}" ]] || extra+=("model_id=${UNIWAVE_MODEL_ID}")
[[ -z "${UNIWAVE_ASSET_ROOT:-}" ]] || extra+=("asset_root=${UNIWAVE_ASSET_ROOT}")
[[ -z "${UNIWAVE_ROBOTWIN_PROTOCOL:-}" ]] || extra+=("robotwin_protocol_path=${UNIWAVE_ROBOTWIN_PROTOCOL}")
[[ -z "${UNIWAVE_DECODER:-}" ]] || extra+=("decoder=${UNIWAVE_DECODER}")
[[ -z "${UNIWAVE_INFERENCE_STEPS:-}" ]] || extra+=("num_inference_steps=${UNIWAVE_INFERENCE_STEPS}")
[[ -z "${UNIWAVE_NOISE_MODE:-}" ]] || extra+=("noise_mode=${UNIWAVE_NOISE_MODE}")
[[ -z "${UNIWAVE_NOISE_SEED:-}" ]] || extra+=("noise_seed=${UNIWAVE_NOISE_SEED}")
exec env CUDA_VISIBLE_DEVICES="$7" python "${UNIWAVE_XPL_ROOT}/setup_policy_server.py" \
    --config_path "${SCRIPT_DIR}/deploy.yml" --overrides \
    "bench_name=$1" "task_name=$2" "ckpt_name=$3" "env_cfg_type=$4" "action_type=$5" \
    "seed=$6" "gpu_id=$7" "policy_name=UniWAVE" "port=$9" "host=${10:-localhost}" "${extra[@]}"
