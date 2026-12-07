#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 4 ]] || { echo "Usage: $0 bench checkpoint robot ee [precompute arguments...]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
[[ "$4" == ee ]] || { echo "Requires ee actions" >&2; exit 2; }
case "$3" in
    arx_x5) format=robodojo-v3 ;;
    aloha_agilex) format=lerobot-v21 ;;
    *) echo "Unsupported robot: $3" >&2; exit 2 ;;
esac
: "${UNIWAVE_DATASET_ROOT:?Set UNIWAVE_DATASET_ROOT to the prepared domain dataset}"
python "${SCRIPT_DIR}/prepare_data.py" --dataset-root "${UNIWAVE_DATASET_ROOT}" --format "$format" \
    --destination "${SCRIPT_DIR}/data/$1-$2-$3-$4"
shift 4
if [[ $# -gt 0 ]]; then
    require_uniwave_root
    exec python "${UNIWAVE_ROOT}/scripts/data/precompute.py" "$@" --dataset-root "${UNIWAVE_DATASET_ROOT}" --dataset-format "$format"
fi
