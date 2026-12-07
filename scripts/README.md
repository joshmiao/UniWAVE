# Training and inference

This guide covers dataset preparation, action decoder pretraining, model training and inference. Run the commands from the installed UniWAVE checkout, and replace the example data paths with your own. For simulator setup and closed-loop evaluation, use `integrations/README.md`.

<a id="data"></a>
<a id="data-preparation"></a>
## 🗃️ Data preparation

### Download

**RoboDojo.** Download the [official dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) and convert it to LeRobot format:

```bash
export ROBODOJO_REVISION=39f5248e862132c25f36ce71a9ded07928a8f607
export UNIWAVE_DOJO_RAW_ROOT=/data/sources/robodojo/data/RoboDojo
export UNIWAVE_DATASET_ROOT=/data/robodojo

huggingface-cli download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision "$ROBODOJO_REVISION" --include 'data/RoboDojo/*' \
  --local-dir /data/sources/robodojo

python scripts/data/prepare_robodojo.py \
  --source-root "$UNIWAVE_DOJO_RAW_ROOT" \
  --output "$UNIWAVE_DATASET_ROOT" --workers 8
```

For Point Map training, download the complete depth snapshot and align it with the corrected RGB episodes:

```bash
huggingface-cli download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision f4c31e4f64377a692a89c991a17018782d4a0de5 \
  --include 'data/RoboDojo_depth/*' --local-dir /data/sources/robodojo_depth
export UNIWAVE_DOJO_DEPTH_ROOT=/data/robodojo_aligned_depth
python scripts/data/prepare_robodojo.py \
  --source-root "$UNIWAVE_DOJO_RAW_ROOT" \
  --depth-source-root /data/sources/robodojo_depth/data/RoboDojo_depth \
  --output "$UNIWAVE_DOJO_DEPTH_ROOT" --workers 8
```

**RoboTwin 2.0.** Download the [RGB/depth dataset](https://huggingface.co/datasets/flex-pi/robotwin_3d):

```bash
export UNIWAVE_DATASET_ROOT=/data/robotwin
huggingface-cli download flex-pi/robotwin_3d --repo-type dataset \
  --revision bee164afe94041d8c3d7dd1203725c41163fc3f4 \
  --exclude '*observation.depth_x264rgb*' \
  --local-dir "$UNIWAVE_DATASET_ROOT"
```

The dataset includes Clean demonstrations and demonstrations collected in randomized environments. Use the supplied Clean selection for Clean training, or both subsets for All training.

### Encode

Training reads precomputed VAE latents to avoid repeatedly encoding the same videos. Prepare RGB and Action Image caches for every model, then add Memory or Point Map caches when the selected configuration requires them. The following example first indexes the RoboDojo action data, then renders and VAE-encodes its Action Images:

```bash
export UNIWAVE_DATASET_ROOT=/data/robodojo
export UNIWAVE_ASSET_ROOT=/data/uniwave/cache
export UNIWAVE_VAE=/data/uniwave/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors

python scripts/data/precompute.py identity \
  --dataset-root "$UNIWAVE_DATASET_ROOT" --stream action \
  --output "$UNIWAVE_ASSET_ROOT/robodojo/identities/action"

python scripts/data/precompute.py vae \
  --dataset-root "$UNIWAVE_DATASET_ROOT" --stream action \
  --source-identity "$UNIWAVE_ASSET_ROOT/robodojo/identities/action/source_identity.json" \
  --renderer-config configs/data/robodojo/renderer.json \
  --vae "$UNIWAVE_VAE" \
  --output "$UNIWAVE_ASSET_ROOT/robodojo/latents/action"
```

To prepare the corresponding RGB cache, repeat the indexing and encoding steps with `--stream rgb`, a separate output directory and `--window-observation-config configs/data/robodojo/observation.json` for encoding. Memory encoding additionally uses `--window-memory --horizon 0`. Dataset and augmentation settings are under `configs/data/robodojo` and `configs/data/robotwin`.

The following commands list the options for RoboTwin preparation, Point Maps and decoder data:

```bash
python scripts/data/prepare_robotwin.py --help
python scripts/data/precompute_pointmap.py --help
python scripts/representation/prepare_action_decoder.py --help
```

Cache the task instructions and the generic ACWM/IDM prompts after setting the dataset, model and cache paths:

```bash
python scripts/data/precompute_text_embeds.py \
  --config-path "$PWD/configs/data/robodojo" --config-name text
python scripts/data/precompute_text_embeds.py \
  --config-path "$PWD/configs/data" --config-name generic_text
```

Use `configs/data/robotwin` for RoboTwin 2.0 task instructions. For a new ACWM or IDM run, create a training configuration that points to the generated text caches:

```bash
python scripts/data/bind_training_text.py \
  --config configs/train/robodojo/idm.yaml \
  --policy-manifest "$UNIWAVE_ASSET_ROOT/robodojo/text/manifest.json" \
  --generic-directory "$UNIWAVE_ASSET_ROOT/mode_prompts" \
  --output "$UNIWAVE_ASSET_ROOT/configs/idm.yaml"
```

Use the generated configuration when launching that run so the model receives the appropriate prompts.

### Use another dataset

Match the camera order, coordinate frame and observation–action timing in the dataset reader. Each command contains 16 values: the left arm followed by the right arm, each represented by position `(x, y, z)`, a unit quaternion `(w, x, y, z)` and gripper opening `g`. Positions are in metres, and gripper openings are normalized to `[0, 1]`. Action Images use the following workspace bounds to map positions into image coordinates:

| Dataset | Arm | Minimum `(x,y,z)` | Maximum `(x,y,z)` |
|---|---|---|---|
| RoboDojo | Left | `(-1.19,-1.34,0.00)` | `(0.59,0.44,1.73)` |
| RoboDojo | Right | `(-0.59,-1.34,0.00)` | `(1.19,0.44,1.73)` |
| RoboTwin 2.0 | Left | `(-1.20,-1.32,0.01)` | `(0.61,0.48,1.76)` |
| RoboTwin 2.0 | Right | `(-0.60,-1.32,0.01)` | `(1.21,0.48,1.75)` |

Choose bounds that cover the new robot's workspace, regenerate its Action Image caches, and validate or retrain the decoder for those bounds. If you change the backbone or VAE, also update the model loader and regenerate any affected caches.

<a id="decoder"></a>
<a id="action-decoder"></a>
## 🎯 Action decoder

The released Policy and IDM checkpoints include their trained CNN action decoder. To pretrain a decoder for new data, prepare VAE-reconstructed Action Images and their corresponding action labels, using both recorded demonstrations and synthetic poses. Then run:

```bash
python scripts/representation/train_action_decoder.py \
  --cache /data/uniwave/cnn/robodojo/real \
  --synthetic-cache /data/uniwave/cnn/robodojo/synthetic \
  --output /data/uniwave/cnn/robodojo/trained \
  --sampler mixed-ratio --synthetic-real-ratio 1/10 \
  --epochs 6 --batch-size 512 --lr 1e-4 --lr-schedule cosine \
  --eval-batch-size 1024 --probe-seed 20261003 --seed 20261003
```

The example trains the RoboDojo decoder. For RoboTwin 2.0, use its corresponding caches and `--epochs 3`. Set the resulting decoder checkpoint path in the model training configuration before launching model training.

<a id="training"></a>
## 🛠️ Training

Download the Wan backbone used for initialization:

```bash
export UNIWAVE_MODEL_ROOT=/data/uniwave/models
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
  --include 'diffusion_pytorch_model*.safetensors' \
  --local-dir "$UNIWAVE_MODEL_ROOT/Wan-AI/Wan2.2-TI2V-5B"
```

Select `policy`, `acwm` or `idm` under `configs/train/robodojo`, `configs/train/robotwin/clean` or `configs/train/robotwin/all`. Append `_pointmap` for Point Map training. Set your prepared cache and decoder paths in the configuration, then launch:

```bash
python -m pip install -e '.[data,train]'
export UNIWAVE_MODEL_ROOT=/data/uniwave/models
export UNIWAVE_DATASET_ROOT=/data/robotwin
export UNIWAVE_ASSET_ROOT=/data/uniwave/cache
accelerate launch --config_file configs/accelerate/zero1.yaml \
  --num_processes 8 scripts/training/train.py \
  --config-path "$PWD/configs/train/robotwin/clean" --config-name policy \
  output_dir=/data/uniwave/runs/robotwin_clean_policy
```

`batch_size` is the batch size per GPU. When changing `--num_processes`, adjust it so that the GPU count, per-GPU batch size and gradient accumulation steps still multiply to `global_batch_size`. Append `resume=auto` to continue an interrupted run from its saved training state with the same GPU count.

<a id="inference"></a>
## ⚡ Inference

Run a downloaded RoboTwin 2.0 Policy model on the included observation. The input contains three RGB images, the current dual-arm end-effector state and a task instruction. This example predicts actions without connecting to a robot or simulator:

```bash
export UNIWAVE_ASSET_ROOT=/data/uniwave
export UNIWAVE_MODEL_ROOT="$UNIWAVE_ASSET_ROOT/models"
python scripts/inference/predict.py \
  --model "$UNIWAVE_MODEL_ROOT/robotwin/clean/policy" \
  --input examples/robotwin/observation.npz \
  --output /data/uniwave/predictions/observation.npz --steps 10
```

The output contains a 32-step action sequence and predicted RGB frames, plus predicted Point Maps when the model supports them. Use `--decoder rule` to select the geometric decoder instead of the CNN.

For direct integration, `model.infer_action(...)` accepts `stage="joint"` for Policy generation, `stage="acwm"` with an `action_video` condition for future prediction, or `stage="idm"` with a `future_video` condition for action reconstruction. Select a checkpoint trained for the requested task. The model interface is defined in `src/uniwave/models/model.py`.
