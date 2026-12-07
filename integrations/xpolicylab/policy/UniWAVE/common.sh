#!/usr/bin/env bash
set -euo pipefail
UNIWAVE_POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIWAVE_XPL_ROOT="$(cd "${UNIWAVE_POLICY_DIR}/../.." && pwd)"
export PYTHONPATH="${UNIWAVE_XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

activate_policy_env() {
    local selected="$1"
    if [[ -x "${selected}/bin/python" ]]; then
        export PATH="${selected}/bin:${PATH}"
    elif [[ "$selected" != current ]]; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$selected"
    fi
}

check_xpl_origin() {
    python "${UNIWAVE_POLICY_DIR}/verify_imports.py" "$@"
}

require_uniwave_root() {
    : "${UNIWAVE_ROOT:?Set UNIWAVE_ROOT to the installed UniWAVE source checkout}"
    [[ -f "${UNIWAVE_ROOT}/pyproject.toml" ]] || { echo "Invalid UNIWAVE_ROOT" >&2; exit 1; }
}
