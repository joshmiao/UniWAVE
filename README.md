<div align="center">

<p align="center"><img src="assets/brand/uniwave-wordmark.png" width="420" alt="UniWAVE"></p>

<h2 align="center">Unifying World as Video for Embodied Intelligence</h2>

<p align="center">
Yikun Miao<sup>1,2,&#42;†</sup> · Hongrui Yin<sup>1,&#42;</sup> · Zhiming Liu<sup>1,&#42;</sup> · Teng Xi<sup>2</sup> · Xiaoyi Pang<sup>1</sup> · Quanxin Shou<sup>1</sup><br>
Ziyu Wang<sup>1</sup> · Bohai Gu<sup>1</sup> · Haodong Wang<sup>1</sup> · Guoxin Zhang<sup>2</sup> · Pengfei Wan<sup>2</sup> · Song Guo<sup>1,✉</sup>
</p>

<p align="center"><img src="assets/brand/affiliations.png" width="377" alt="1 The Hong Kong University of Science and Technology; 2 KlingAI"></p>

<sup>&#42;</sup> Equal contribution &nbsp; <sup>✉</sup> Corresponding author &nbsp; <sup>†</sup> Work conducted during an internship at KlingAI

<p>
  <a href="https://joshmiao.github.io/UniWAVE/"><img src="https://img.shields.io/badge/Project-Website-3178C6?style=flat-square&amp;logo=googlechrome&amp;logoColor=white" alt="Project website"></a>
  <a href="https://arxiv.org/pdf/2612.11656"><img src="https://img.shields.io/badge/arXiv-2612.11656-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv paper"></a>
  <a href="https://huggingface.co/joshmiao/UniWAVE"><img src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face models"></a>
  <a href="https://github.com/joshmiao/UniWAVE"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=flat-square&amp;logo=github&amp;logoColor=white" alt="GitHub code"></a>
</p>

**Robot control and world modeling through video generation.**

</div>

<p align="center"><img src="assets/figures/method.png" width="100%" alt="UniWAVE paper overview: action video encoding, a shared video diffusion transformer, and joint attention"></p>

<a id="contents"></a>
## 📑 Contents

- [Introducing UniWAVE](#introducing-uniwave)
- [Quick Start](#quick-start)
- [Results](#results)
- [Data & Training](#data--training)
- [Repository Structure](#repository-structure)
- [Visualization](#visualization)
- [Real-World Manipulation](#real-world-manipulation)

<a id="news"></a>
## 📢 News

- **December 2026** — 🎉 We release the [paper](https://arxiv.org/pdf/2612.11656), [code](https://github.com/joshmiao/UniWAVE) and [pretrained models](https://huggingface.co/joshmiao/UniWAVE). Check them out!

<a id="release-checklist"></a>
## ✅ Release Checklist

- [x] Release the paper and project website.
- [x] Release the data preparation code and model training scripts.
- [x] Release the inference code and evaluation adapters for RoboDojo and RoboTwin 2.0.
- [x] Release the pretrained Policy, ACWM and IDM checkpoints.

<a id="introducing-uniwave"></a>
## 🌊 Introducing UniWAVE

UniWAVE uses **one video generation framework** for robot control and world modeling. It represents end-effector poses and gripper states as **Action Images**, allowing a pretrained video diffusion transformer to model actions alongside RGB video and optional 3D Point Maps.

- **Coupled video and action.** Shared transformer weights couple visual and action representations during both training and prediction.
- **Shared generation loss.** Video and actions use the same video-generation objective, providing a common foundation for video pretraining, embodied post-training and reinforcement learning.
- **Video generation as policy.** The video model generates action sequences and future observations, enabling it to serve as both a policy and a world model.

<p align="center"><img src="assets/figures/architecture.gif" width="100%" alt="Animated UniWAVE architecture: encode observations, initialize target latents, jointly denoise, decode videos, and execute actions"></p>

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Installation

We tested UniWAVE with **Python 3.11, PyTorch 2.11 and CUDA 12.8**. The following commands create the model environment and install the dependencies for data preparation and evaluation.

```bash
git clone https://github.com/joshmiao/UniWAVE.git
cd UniWAVE
conda create -n uniwave python=3.11 -y
conda activate uniwave
conda install -c conda-forge ffmpeg -y
python -m pip install torch==2.11.0 torchvision==0.26.0 torchcodec==0.11.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[data,eval]'
export UNIWAVE_ROOT="$PWD"
```

### 2. Pretrained Models

Choose the model that matches your application:

- **Policy:** generate robot actions from observations and a task instruction.
- **Action-conditioned world modeling (ACWM):** predict future observations for a given action sequence.
- **Inverse dynamics modeling (IDM):** recover robot actions from a sequence of observations.

Models with **Point Maps** also predict the scene's 3D geometry.

| Benchmark | Training setting | Task | Point Maps | Download links |
| :--- | :--- | :--- | :---: | :--- |
| RoboDojo | — | Policy | — | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robodojo/policy/model.pt?download=true) |
| RoboDojo | — | Policy | ✓ | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robodojo/policy_pointmap/model.pt?download=true) |
| RoboDojo | — | ACWM | ✓ | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robodojo/acwm_pointmap/model.pt?download=true) |
| RoboDojo | — | IDM | ✓ | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robodojo/idm_pointmap/model.pt?download=true) |
| RoboTwin 2.0 | Clean | Policy | — | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robotwin/clean/policy/model.pt?download=true) |
| RoboTwin 2.0 | Clean | Policy | ✓ | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robotwin/clean/policy_pointmap/model.pt?download=true) |
| RoboTwin 2.0 | All | Policy | — | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robotwin/all/policy/model.pt?download=true) |
| RoboTwin 2.0 | All | Policy | ✓ | 🤗 [Download](https://huggingface.co/joshmiao/UniWAVE/resolve/main/models/robotwin/all/policy_pointmap/model.pt?download=true) |

RoboTwin 2.0 offers two training settings: **Clean** uses clean demonstrations, while **All** combines Clean and Randomized demonstrations. RoboDojo models use two RGB Memory frames from the episode; RoboTwin 2.0 models do not use Memory.

The table links download the model weights. Use the command below to download **the model and its required components**, including the configuration, VAE and text encoder. Replace `/data/uniwave` with your storage location and run `huggingface-cli login` if authentication is required.

```bash
export UNIWAVE_ASSET_ROOT=/data/uniwave
export UNIWAVE_MODEL_ROOT="$UNIWAVE_ASSET_ROOT/models"
export UNIWAVE_MODEL_ID=robodojo/policy
python scripts/assets/download.py \
  --manifest assets/model_index.json --asset "$UNIWAVE_MODEL_ID" \
  --output-root "$UNIWAVE_ASSET_ROOT"
```

Set `UNIWAVE_MODEL_ID` to the path after `models/` in the chosen download link, such as `robotwin/clean/policy_pointmap`. Load the downloaded `model.pt` together with its matching `config.yaml`.

### 3. Benchmark Evaluation

Install the simulators and adapters following the [benchmark setup guide](integrations/README.md). The examples below run a Policy checkpoint in each simulator, using CNN decoding and 10 denoising steps.

**RoboDojo.** The official launcher runs the Stack Bowls task and summarizes its success rate and score:

```bash
export UNIWAVE_BENCH_ROOT=/data/simulators/RoboDojo
export UNIWAVE_MODEL_ID=robodojo/policy
export UNIWAVE_CONFIG="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/config.yaml"
export UNIWAVE_CHECKPOINT="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/model.pt"
export EVAL_ENV_TYPE=sim UNIWAVE_DECODER=cnn UNIWAVE_INFERENCE_STEPS=10
cd "$UNIWAVE_BENCH_ROOT"
bash scripts/robodojo.sh eval \
  --policy-dir "$UNIWAVE_BENCH_ROOT/XPolicyLab/policy/UniWAVE" \
  --ckpt cotrain --policy-env uniwave --eval-env RoboDojo \
  --env-cfg arx_x5 --action-type ee --policy-gpu 0 --env-gpu 1 \
  --task stack_bowls --seed 0 --eval-num native
bash scripts/robodojo.sh summarize
```

Replace the example paths, environment names and GPU indices for your setup.

**RoboTwin 2.0.** Download the Clean-trained Policy model and run the native evaluator from the UniWAVE environment:

```bash
cd "$UNIWAVE_ROOT"
export UNIWAVE_MODEL_ID=robotwin/clean/policy
python scripts/assets/download.py \
  --manifest assets/model_index.json --asset "$UNIWAVE_MODEL_ID" \
  --output-root "$UNIWAVE_ASSET_ROOT"
export UNIWAVE_SOURCE_ROOT="$UNIWAVE_ROOT"
export UNIWAVE_PYTHON="$(command -v python)"
export ROBOTWIN_ROOT=/data/simulators/RoboTwin
export ROBOTWIN_PYTHON=/path/to/robotwin-environment/bin/python
export UNIWAVE_CONFIG="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/config.yaml"
export UNIWAVE_CHECKPOINT="$UNIWAVE_MODEL_ROOT/$UNIWAVE_MODEL_ID/model.pt"
export UNIWAVE_TARGET_PROTOCOL="$UNIWAVE_ASSET_ROOT/shared/robotwin/target_protocol.json"
export ROBOTWIN_OUTPUT_ROOT=/data/uniwave/results/robotwin_clean_policy
python scripts/evaluation/robotwin.py --config configs/evaluation/robotwin.yaml
```

Edit `configs/evaluation/robotwin.yaml` to select tasks, CNN or Rule decoding, and GPUs. The example runs **Adjust Bottle** in Clean and Randomized scenes.

<a id="results"></a>
## 📊 Results

### RoboDojo

Adding **Point Map prediction** improves both task success and progress scores on RoboDojo. The results below use the benchmark's official category averages.

| Model | Success rate (%) ↑ | Score ↑ |
| :--- | ---: | ---: |
| UniWAVE | 19.53 | 26.07 |
| UniWAVE + Point Map | **21.11** | **27.29** |

### RoboTwin 2.0

UniWAVE achieves strong success rates in both **Clean and Randomized environments**. Training on both types of demonstrations substantially improves performance in randomized scenes.

| Training data | Model | Clean ↑ | Randomized ↑ |
| :--- | :--- | ---: | ---: |
| Clean | UniWAVE | 90.20 | 33.20 |
| Clean | UniWAVE + Point Map | **91.32** | **35.60** |
| All | UniWAVE | **95.24** | **95.22** |
| All | UniWAVE + Point Map | 94.50 | 94.06 |

Both benchmarks use **CNN action decoding** with **10 denoising steps**.

<a id="data--training"></a>
## 🛠️ Data & Training

Train UniWAVE on **RoboDojo or RoboTwin 2.0**, or adapt it to your own robot demonstrations. The [training guide](scripts/README.md) covers data download, preprocessing and model training.

After preparing the RoboTwin 2.0 Clean training caches and decoder, use the following command to train a Policy model on eight GPUs:

```bash
python -m pip install -e '.[train]'
export UNIWAVE_MODEL_ROOT=/data/uniwave/models
export UNIWAVE_DATASET_ROOT=/data/robotwin
export UNIWAVE_ASSET_ROOT=/data/uniwave/cache
accelerate launch --config_file configs/accelerate/zero1.yaml \
  --num_processes 8 scripts/training/train.py \
  --config-path "$PWD/configs/train/robotwin/clean" --config-name policy \
  output_dir=/data/uniwave/runs/robotwin_clean_policy
```

For a new robot or dataset, configure its **coordinate frame, action units, workspace and camera conventions**, including observation–action timing. If the workspace changes, regenerate the action caches and validate or retrain the decoder. The training guide includes the workspace settings for both benchmarks.

<a id="repository-structure"></a>
## 🗂️ Repository Structure

```text
UniWAVE/
├── README.md                    # Quick start and results
├── src/
│   ├── uniwave/
│   │   ├── data/                # Datasets, augmentation and caches
│   │   ├── representation/      # Action Images and Point Maps
│   │   ├── models/              # Shared video model
│   │   ├── training/            # Training objectives and utilities
│   │   ├── inference/           # Model loading and prediction
│   │   └── evaluation/          # Metrics and benchmark execution
│   └── fastwam/                 # Modified backbone components
├── configs/                     # Data, model and experiment settings
├── scripts/                     # Commands and usage guide
├── integrations/
│   ├── robotwin/                # RoboTwin 2.0 integration
│   └── xpolicylab/              # XPolicyLab and RoboDojo adapter
├── assets/                      # Model index and README figures
├── examples/                    # Recorded observations
├── tests/                       # Model, data and evaluation checks
├── third_party/licenses/        # Upstream licenses and attribution
└── website/                     # Project page, paper and demonstrations
```

<a id="visualization"></a>
## 🎬 Visualization

### Policy Execution

UniWAVE completes **Stack Blocks** by generating **actions and 3D scene predictions together**. As the robot executes each action chunk, new observations let the model update its plan.

<p align="center"><img src="assets/figures/closed-loop.png" width="100%" alt="Paper appendix visualization of Stack Blocks: RGB observations and predicted action videos, colored point clouds and Point Maps across four control steps"></p>

### Action-Conditioned World Modeling

UniWAVE predicts **how unfamiliar actions change the world**. In this Sweep Blocks example, it captures arm motion and scene geometry under perturbed actions more faithfully than Cosmos and DreamDojo.

<p align="center"><img src="assets/figures/acwm.png" width="100%" alt="ACWM comparison on Sweep Blocks under a 15 cm action perturbation: ground truth and predictions with error maps for Cosmos, DreamDojo and UniWAVE, showing head and wrist views at three timesteps"></p>

<a id="real-world-manipulation"></a>
## 🤖 Real-World Manipulation

UniWAVE controls an **AgileX Cobot Magic** robot on tasks requiring **precise placement, object stacking and multi-step coordination**. We demonstrate these capabilities in both **standard and randomized settings**, including changes in object appearance, placement and visual distractors.

| Setting | Pack Three Objects | Stack Three Cups | Insert Tubes | Toast Bread |
| :--- | :---: | :---: | :---: | :---: |
| **Standard** | ![Pack Three Objects](https://joshmiao.github.io/UniWAVE/media/real-robot/pnp.jpg) | ![Stack Three Cups](https://joshmiao.github.io/UniWAVE/media/real-robot/cup.jpg) | ![Insert Tubes](https://joshmiao.github.io/UniWAVE/media/real-robot/tube.jpg) | ![Toast Bread](https://joshmiao.github.io/UniWAVE/media/real-robot/bread.jpg) |
| **Randomized** | ![Pack Three Objects in a randomized setting](https://joshmiao.github.io/UniWAVE/media/real-robot/pnp_rand.jpg) | ![Stack Three Cups in a randomized setting](https://joshmiao.github.io/UniWAVE/media/real-robot/cup_rand.jpg) | ![Insert Tubes in a randomized setting](https://joshmiao.github.io/UniWAVE/media/real-robot/tube_rand_hard.jpg) | ![Toast Bread in a randomized setting](https://joshmiao.github.io/UniWAVE/media/real-robot/bread_rand.jpg) |

See the [project page](https://joshmiao.github.io/UniWAVE/#real-world) for all real-world demonstrations.

<a id="acknowledgement"></a>
## 🙏 Acknowledgement

We thank the teams behind [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), [RoboDojo](https://robodojo-benchmark.com/), [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) for their open-source models, benchmarks and tools.

<a id="citation"></a>
## 📚 Citation

If you find UniWAVE useful in your research, please cite:

```bibtex
@misc{miao2026uniwaveunifyingworldvideo,
      title={UniWAVE: Unifying World as Video for Embodied Intelligence},
      author={Yikun Miao and Hongrui Yin and Zhiming Liu and Teng Xi and Xiaoyi Pang and Quanxin Shou and Ziyu Wang and Bohai Gu and Haodong Wang and Guoxin Zhang and Pengfei Wan and Song Guo},
      year={2026},
      eprint={2612.11656},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.11656},
}
```

<a id="license"></a>
## 📄 License

UniWAVE code and checkpoints are released under [Apache 2.0](LICENSE). Modified FastWAM components retain their MIT license; external datasets, simulators and model components retain their original licenses. See `NOTICE` for attribution.
