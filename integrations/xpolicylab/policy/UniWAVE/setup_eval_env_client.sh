#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 10 ]] || { echo "Usage: $0 bench task checkpoint robot ee seed gpu env info port [host]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
activate_policy_env "$8"
check_xpl_origin
source "${UNIWAVE_XPL_ROOT}/utils/resolve_eval_env_type.sh"
mode=$(resolve_eval_env_type)
eval_batch=$(python -c 'import sys,yaml; print(str(yaml.safe_load(open(sys.argv[1]))["eval_batch"]).lower())' "${SCRIPT_DIR}/deploy.yml")
export CUDA_VISIBLE_DEVICES="$7"
if [[ "$mode" == debug ]]; then
    exec python "${UNIWAVE_XPL_ROOT}/utils/debug_env_client.py" \
        --bench_name "$1" --task_name "$2" --env_cfg_type "$4" --action_type "$5" \
        --policy_name UniWAVE --protocol ws --host "${11:-localhost}" --port "${10}" --eval_batch "$eval_batch"
fi
[[ "$mode" == sim ]] || { echo "Use the native RoboTwin plugin or RoboDojo sim/debug client" >&2; exit 2; }
: "${UNIWAVE_BENCH_ROOT:?Set UNIWAVE_BENCH_ROOT to the benchmark workspace}"
# Benchmark launchers use workspace/XPolicyLab directly. Do not silently select
# a stale embedded adapter or mutate the user's existing benchmark checkout.
selected=$(realpath "${UNIWAVE_BENCH_ROOT}/XPolicyLab")
[[ "$selected" == "${UNIWAVE_XPL_ROOT}" ]] || {
    echo "Benchmark workspace/XPolicyLab must point to ${UNIWAVE_XPL_ROOT}; create a separate workspace integration." >&2
    exit 2
}
exec bash "${UNIWAVE_BENCH_ROOT}/scripts/eval_policy.sh" \
    --root_dir "${UNIWAVE_BENCH_ROOT}" --bench_name "$1" --task_name "$2" \
    --env_cfg_type "$4" --policy_name UniWAVE --seed "$6" --device_id "$7" \
    --additional_info "$9" --host "${11:-localhost}" --port "${10}" --protocol ws --eval_batch "$eval_batch"
