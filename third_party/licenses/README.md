# Third-party notices

UniWAVE retains the [FastWAM MIT license](LICENSE-FastWAM-MIT.txt) and original copyright notices of its FastWAM-derived implementation. The following licenses apply to the listed components independently of that license.

| Component | Source paths | License |
|---|---|---|
| LeRobot data utilities | `src/fastwam/datasets/lerobot/constants.py`, `lerobot/datasets/{compute_stats,utils,video_utils}.py`, `lerobot/lerobot_dataset.py` | [Apache 2.0](LICENSE-Apache-2.0.txt), Hugging Face notices retained |
| Training utilities | `src/fastwam/utils/misc.py` | [Apache 2.0](LICENSE-Apache-2.0.txt), NVIDIA notices retained |
| Rotation utilities | `src/fastwam/datasets/lerobot/utils/rotation.py` and `transforms/rotation.py` | [BSD](LICENSE-PyTorch3D-BSD.txt), Meta notices retained |
| XPolicyLab adapter scaffolding | `integrations/xpolicylab` | [XPolicyLab Apache 2.0](../../integrations/xpolicylab/LICENSE.XPolicyLab) |
| Native RoboTwin evaluator patch | `integrations/robotwin/patches/native-evaluator.patch` | [RoboTwin MIT](../../integrations/robotwin/LICENSE.RoboTwin) |

Wan2.2, the Wan VAE, UMT5 encoder and tokenizer use Apache 2.0. RoboTwin robot assets retain their MIT license. External datasets and simulators retain their original licenses. Copyright notices are preserved in the corresponding source files.
