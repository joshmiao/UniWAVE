#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 6 ]] || { echo "Usage: $0 bench checkpoint robot ee seed gpu [Hydra overrides...]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
require_uniwave_root
: "${UNIWAVE_TRAIN_PROCESSES:?Set UNIWAVE_TRAIN_PROCESSES to the recipe process count}"
: "${UNIWAVE_TRAIN_CONFIG:?Set UNIWAVE_TRAIN_CONFIG to a public training YAML}"
[[ ( "$3" == arx_x5 || "$3" == aloha_agilex ) && "$4" == ee ]] || { echo "Requires arx_x5 or aloha_agilex with ee actions" >&2; exit 2; }
# The shared shell helper expects a workspace/XPolicyLab path. Supply an isolated
# alias so an arbitrary clone basename never selects an older sibling checkout.
metadata_workspace=$(mktemp -d)
trap 'rm -f "${metadata_workspace}/XPolicyLab"; rmdir "${metadata_workspace}"' EXIT
ln -s "${UNIWAVE_XPL_ROOT}" "${metadata_workspace}/XPolicyLab"
action_dim=$(bash "${UNIWAVE_XPL_ROOT}/utils/get_action_dim.sh" "${metadata_workspace}" "$3" "$4")
[[ "$action_dim" == 16 ]] || { echo "Checkpoint requires dual-arm EEF16" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$6"
python "${SCRIPT_DIR}/train.py" "$@"
