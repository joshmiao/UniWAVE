#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 3 ]] || { echo "Usage: $0 manifest.json model_id output_root [--verify-only]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
require_uniwave_root
manifest=$1
model_id=$2
output_root=$3
shift 3
exec python "${UNIWAVE_ROOT}/scripts/assets/download.py" \
    --manifest "$manifest" --asset "$model_id" --output-root "$output_root" "$@"
