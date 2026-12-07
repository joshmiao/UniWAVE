"""Parse the public ZeRO1 launch configuration without initializing CUDA."""
from pathlib import Path
from types import SimpleNamespace

from accelerate.commands.config.config_args import load_config_from_file
from accelerate.utils import DeepSpeedPlugin, DistributedType
from omegaconf import OmegaConf

from fastwam.trainer import _configure_deepspeed_clipping


def test_zero1_configuration_matches_recipe_and_disables_offload(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    config = load_config_from_file(str(root / "configs/accelerate/zero1.yaml"))
    assert config.distributed_type == DistributedType.DEEPSPEED
    recipe = OmegaConf.load(root / "configs/train/robodojo/policy.yaml")
    plugin = DeepSpeedPlugin(hf_ds_config=config.deepspeed_config["deepspeed_config_file"],
                            gradient_accumulation_steps=recipe.gradient_accumulation_steps,
                            zero3_init_flag=False)
    plugin.set_mixed_precision(recipe.mixed_precision)
    accelerator = SimpleNamespace(distributed_type=DistributedType.DEEPSPEED,
                                  state=SimpleNamespace(deepspeed_plugin=plugin))
    _configure_deepspeed_clipping(accelerator, recipe.max_grad_norm)
    ds = plugin.deepspeed_config
    assert ds["gradient_accumulation_steps"] == 1
    assert ds["gradient_clipping"] == 1.0
    assert ds["bf16"]["enabled"] is True
    zero = ds["zero_optimization"]
    assert zero["stage"] == 1
    assert zero["offload_optimizer"]["device"] == zero["offload_param"]["device"] == "none"
    assert zero["overlap_comm"] is False and zero["contiguous_gradients"] is False
    assert zero["reduce_bucket_size"] == zero["allgather_bucket_size"] == 200_000_000
