# Benchmark evaluation

This guide connects UniWAVE to RoboDojo and RoboTwin 2.0 for closed-loop Policy evaluation. Install the model environment first and keep each simulator in its own Python environment. Replace the example paths and GPU assignments with those for your machine.

<a id="robodojo"></a>
## 🤖 RoboDojo

<a id="robodojo-install"></a>
### Install

First install [RoboDojo and its simulator assets](https://robodojo-benchmark.com/doc/usage/install-and-download/). Use a dedicated benchmark workspace containing `env_cfg/` and `scripts/robodojo.sh`. The model and simulator run in separate Python environments.

From your UniWAVE checkout, install the adapter into the benchmark's XPolicyLab directory:

```bash
export UNIWAVE_ROOT="$PWD"
export UNIWAVE_BENCH_ROOT=/data/simulators/RoboDojo
export POLICY_DIR="$UNIWAVE_BENCH_ROOT/XPolicyLab/policy/UniWAVE"

# In a newly prepared benchmark workspace, install the tested framework revision.
if [ ! -d "$UNIWAVE_BENCH_ROOT/XPolicyLab" ]; then
  git clone https://github.com/XPolicyLab/XPolicyLab.git "$UNIWAVE_BENCH_ROOT/XPolicyLab"
fi
git -C "$UNIWAVE_BENCH_ROOT/XPolicyLab" checkout 24c49cb3e217080af6c66bd7704711d78562fbe0
mkdir -p "$POLICY_DIR"
cp -R "$UNIWAVE_ROOT/integrations/xpolicylab/policy/UniWAVE/." "$POLICY_DIR/"
conda activate uniwave
bash "$POLICY_DIR/install.sh"
```

Install XPolicyLab in the simulator environment too:

```bash
conda run -n RoboDojo python -m pip install -e "$UNIWAVE_BENCH_ROOT/XPolicyLab"
```

Replace `RoboDojo` with your simulator environment name. Use the host's NVIDIA graphics libraries and a working Vulkan installation. The simulator's installation guide covers driver and container setup.

<a id="robodojo-select-a-model-and-decoder"></a>
### Select a model and decoder

Download a Policy checkpoint and its dependencies:

```bash
export UNIWAVE_ASSET_ROOT=/data/uniwave
export UNIWAVE_MODEL_ROOT="$UNIWAVE_ASSET_ROOT/models"
export UNIWAVE_MODEL_ID=robodojo/policy
python "$UNIWAVE_ROOT/scripts/assets/download.py" \
  --manifest "$UNIWAVE_ROOT/assets/model_index.json" \
  --asset "$UNIWAVE_MODEL_ID" --output-root "$UNIWAVE_ASSET_ROOT"
export UNIWAVE_CONFIG="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/config.yaml"
export UNIWAVE_CHECKPOINT="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/model.pt"
export EVAL_ENV_TYPE=sim
export UNIWAVE_DECODER=cnn
export UNIWAVE_INFERENCE_STEPS=10
export UNIWAVE_NOISE_MODE=episode_stream
```

Use `robodojo/policy_pointmap` for Point Maps, or set `UNIWAVE_DECODER=rule` for Rule decoding.

<a id="robodojo-evaluate-one-task"></a>
### Evaluate one task

The example evaluates Stack Bowls with seed 0, assigning GPU 0 to the model and GPU 1 to simulation. The final command summarizes the completed episodes:

```bash
cd "$UNIWAVE_BENCH_ROOT"
policy_args=(--policy-dir "$POLICY_DIR" --ckpt cotrain
             --policy-env uniwave --eval-env RoboDojo
             --env-cfg arx_x5 --action-type ee --policy-gpu 0 --env-gpu 1)
bash scripts/robodojo.sh eval "${policy_args[@]}" \
  --task stack_bowls --seed 0 --eval-num native
bash scripts/robodojo.sh summarize
```

`--eval-num native` uses the official layout count for each task. Change `--task` to evaluate another task with the same model and inference settings.

<a id="robodojo-evaluate-the-full-benchmark"></a>
### Evaluate the full benchmark

Run all capability categories at seeds 0, 1 and 2 with the same checkpoint and inference settings:

```bash
for seed in 0 1 2; do
  bash scripts/robodojo.sh benchmark "${policy_args[@]}" \
    --dimension generalization,memory,precision,long-horizon,open \
    --seed "$seed" --eval-num native || exit 1
done
bash scripts/robodojo.sh summarize
```

<a id="robotwin"></a>
<a id="robotwin-20"></a>
## 🤖 RoboTwin 2.0

<a id="robotwin-install"></a>
### Install

Install the [UniWAVE model environment](../README.md#quick-start) first. Then prepare a separate Python 3.10 simulator environment. Run the following from the UniWAVE checkout:

```bash
export UNIWAVE_SOURCE_ROOT="$PWD"
export UNIWAVE_PYTHON="$(command -v python)"
export ROBOTWIN_ROOT=/data/simulators/RoboTwin
python integrations/robotwin/install.py --destination "$ROBOTWIN_ROOT"

conda create -n robotwin python=3.10 -y
conda activate robotwin
export ROBOTWIN_PYTHON="$(command -v python)"
bash "$UNIWAVE_SOURCE_ROOT/integrations/robotwin/install_environment.sh"
```

The installer includes the tested RoboTwin, cuRobo and Warp versions. A working NVIDIA graphics driver and Vulkan installation are required.

<a id="robotwin-download-and-bind-assets"></a>
### Download and bind assets

With the simulator environment active, download the official objects, textures and embodiment assets:

```bash
cd "$ROBOTWIN_ROOT"
bash script/_download_assets.sh
conda activate uniwave
cd "$UNIWAVE_SOURCE_ROOT"
```

Download the model and configure the simulator to use its matching robot geometry. This step sets the robot description and control configuration used for end-effector execution:

```bash
export UNIWAVE_ASSET_ROOT=/data/uniwave
export UNIWAVE_MODEL_ROOT="$UNIWAVE_ASSET_ROOT/models"
export UNIWAVE_MODEL_ID=robotwin/clean/policy
python scripts/assets/download.py \
  --manifest assets/model_index.json --asset "$UNIWAVE_MODEL_ID" \
  --output-root "$UNIWAVE_ASSET_ROOT"
export UNIWAVE_TARGET_PROTOCOL="$UNIWAVE_ASSET_ROOT/shared/robotwin/target_protocol.json"
python integrations/robotwin/prepare_assets.py \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --target-protocol "$UNIWAVE_TARGET_PROTOCOL" --bind
```

<a id="robotwin-evaluate-a-task"></a>
### Evaluate a task

Set the model paths and a new output directory. The supplied configuration evaluates Adjust Bottle in both Clean and Randomized scenes:

```bash
export UNIWAVE_CONFIG="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/config.yaml"
export UNIWAVE_CHECKPOINT="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/model.pt"
export ROBOTWIN_OUTPUT_ROOT=/data/uniwave/results/robotwin_clean_policy
python scripts/evaluation/robotwin.py --config configs/evaluation/robotwin.yaml
```

Edit `configs/evaluation/robotwin.yaml` to select tasks, test scenes, GPUs and decoder. Use `robotwin/all/policy` for All training, or append `_pointmap` for Point Maps.

<a id="robotwin-evaluate-all-tasks"></a>
### Evaluate all tasks

To evaluate the full benchmark, create a configuration containing all 50 tasks and the GPUs you want to use. Run the following from the repository root:

```bash
mkdir -p /data/uniwave/evaluation
python - <<'PYCODE'
import json
from pathlib import Path
import yaml

config = yaml.safe_load(Path("configs/evaluation/robotwin.yaml").read_text())
task_map = json.loads(Path("configs/data/robotwin/task_episode_map.json").read_text())
config["evaluation"]["tasks"] = sorted(task_map["tasks"])
config["batch"]["gpu_ids"] = [0, 1]
Path("/data/uniwave/evaluation/robotwin_all_tasks.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False)
)
PYCODE
export ROBOTWIN_OUTPUT_ROOT=/data/uniwave/results/robotwin_clean_policy_all_tasks
python scripts/evaluation/robotwin.py \
  --config /data/uniwave/evaluation/robotwin_all_tasks.yaml
```

For XPolicyLab transport, pass `--xpolicylab-root /path/to/XPolicyLab` during installation and use `xpolicylab/policy/UniWAVE/README.md`.
