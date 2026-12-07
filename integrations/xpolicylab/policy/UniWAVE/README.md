# UniWAVE for XPolicyLab

This adapter connects UniWAVE to XPolicyLab for RoboDojo and RoboTwin 2.0 evaluation with end-effector control. It runs the model in a policy server and exchanges observations and actions with the simulator.

<a id="install"></a>
## ⚙️ Install

Create the model environment using the [UniWAVE Quick Start](https://github.com/joshmiao/UniWAVE#quick-start). After placing this adapter in `XPolicyLab/policy/UniWAVE`, run the following from the benchmark workspace containing `XPolicyLab/` and `env_cfg/`:

```bash
export UNIWAVE_BENCH_ROOT="$PWD"
export UNIWAVE_ROOT=/path/to/UniWAVE
conda activate uniwave
cd XPolicyLab/policy/UniWAVE
bash install.sh
```

<a id="pretrained-models"></a>
## 🤗 Pretrained Models

Sign in with an account authorized to access the model repository, then select a model:

```bash
huggingface-cli login
export UNIWAVE_ASSET_ROOT=/data/uniwave
export UNIWAVE_MODEL_ROOT="$UNIWAVE_ASSET_ROOT/models"
export UNIWAVE_MODEL_ID=robodojo/policy
bash download.sh "$UNIWAVE_ROOT/assets/model_index.json" \
  "$UNIWAVE_MODEL_ID" "$UNIWAVE_ASSET_ROOT"
export UNIWAVE_CONFIG="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/config.yaml"
export UNIWAVE_CHECKPOINT="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/model.pt"
```

Use `robodojo/policy_pointmap` to include Point Map prediction. For RoboTwin 2.0, select `robotwin/clean/policy` or `robotwin/all/policy`, appending `_pointmap` for the corresponding Point Map model.

<a id="robodojo"></a>
## 🤖 RoboDojo

Run from `XPolicyLab/policy/UniWAVE`. This example uses policy GPU 0, simulator GPU 1, and the `uniwave`/`RoboDojo` environments:

```bash
export EVAL_ENV_TYPE=sim
export UNIWAVE_DECODER=cnn
export UNIWAVE_INFERENCE_STEPS=10
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls cotrain arx_x5 ee \
  0 0 1 uniwave RoboDojo
```

The positional arguments are benchmark, task, checkpoint label, robot, action type, seed, policy GPU, simulator GPU, policy environment and simulator environment. The explicit model paths above select the weights; `cotrain` identifies the run in the benchmark launcher.

<a id="robotwin-20"></a>
## 🤖 RoboTwin 2.0

Install RoboTwin using the [benchmark guide](https://github.com/joshmiao/UniWAVE/blob/main/integrations/README.md#robotwin), adding `--xpolicylab-root /path/to/XPolicyLab`. Then start the server:

```bash
export UNIWAVE_MODEL_ID=robotwin/clean/policy
bash download.sh "$UNIWAVE_ROOT/assets/model_index.json" \
  "$UNIWAVE_MODEL_ID" "$UNIWAVE_ASSET_ROOT"
export UNIWAVE_CONFIG="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/config.yaml"
export UNIWAVE_CHECKPOINT="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/model.pt"
export UNIWAVE_ROBOTWIN_PROTOCOL="$UNIWAVE_ASSET_ROOT/shared/robotwin/target_protocol.json"
bash setup_eval_policy_server.sh RoboTwin adjust_bottle clean aloha_agilex ee \
  0 0 uniwave 9000 0.0.0.0
```

In another terminal, set the task, test condition and server URL in `$UNIWAVE_ROOT/configs/evaluation/robotwin_xpolicylab.yaml`. Write the actual values in this file rather than shell environment variables. Then start the simulator client to send observations to the policy server and execute the returned actions:

```bash
cd "$ROBOTWIN_ROOT"
"$ROBOTWIN_PYTHON" script/eval_policy.py \
  --config "$UNIWAVE_ROOT/configs/evaluation/robotwin_xpolicylab.yaml"
```

<a id="training"></a>
## 🛠️ Training

Prepare the dataset and caches following `scripts/README.md` in the UniWAVE checkout. The commands below select the prepared RoboDojo data and launch Policy training on eight GPUs through XPolicyLab:

```bash
export UNIWAVE_DATASET_ROOT=/data/robodojo
bash process_data.sh RoboDojo cotrain arx_x5 ee
export UNIWAVE_TRAIN_CONFIG="$UNIWAVE_ROOT/configs/train/robodojo/policy.yaml"
export UNIWAVE_TRAIN_PROCESSES=8
bash train.sh RoboDojo cotrain arx_x5 ee 0 0,1,2,3,4,5,6,7 \
  batch_size=64 model.aux_max_samples_per_rank=4
```
