#!/usr/bin/env bash
# Run explicitly inside a newly created dedicated simulator environment.
set -euo pipefail
: "${ROBOTWIN_ROOT:?Set the pinned checkout created by install.py}"
: "${ROBOTWIN_PYTHON:?Set the dedicated simulator environment Python}"
"$ROBOTWIN_PYTHON" -m pip install torch==2.4.1 torchvision==0.19.1 numpy==1.26.4
"$ROBOTWIN_PYTHON" -m pip install -r "$ROBOTWIN_ROOT/script/requirements.txt" toppra==0.6.3
"$ROBOTWIN_PYTHON" -m pip install 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.8'
"$ROBOTWIN_PYTHON" "$(dirname "$0")/patch_simulator.py"
git clone https://github.com/NVlabs/curobo.git "$ROBOTWIN_ROOT/envs/curobo"
git -C "$ROBOTWIN_ROOT/envs/curobo" checkout --detach 0a50de1ba72db304195d59d9d0b1ed269696047f
"$ROBOTWIN_PYTHON" -m pip install --no-build-isolation warp-lang==1.6.0 -e "$ROBOTWIN_ROOT/envs/curobo"
"$ROBOTWIN_PYTHON" - <<'PYTHON'
import torch
import warp as wp

wp.init()
values = torch.arange(4, dtype=torch.float32, device="cpu")
if not wp.torch.device_from_torch(values.device).is_cpu or not torch.equal(
    wp.to_torch(wp.from_torch(values)), values
):
    raise RuntimeError("cuRobo requires working Warp–PyTorch device and tensor conversion")
PYTHON
