#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
require_uniwave_root
# Run inside the environment you intend to use. No environment is created here.
# Pin the tested CUDA wheel family before dependency resolution. The default
# PyPI PyTorch 2.11 build uses CUDA 13 and is not this release's runtime stack.
python -m pip install torch==2.11.0 torchvision==0.26.0 torchcodec==0.11.1 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e "${UNIWAVE_ROOT}[data,train,eval]" -e "${UNIWAVE_XPL_ROOT}"
check_xpl_origin --uniwave
