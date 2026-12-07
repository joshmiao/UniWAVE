"""Locate current packaged source; logical evidence keys are not import aliases."""
from pathlib import Path
import sys

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_FILES = {
    "pointmap_preview": "evaluation/visualization/pointmap_preview.py",
    "pointmap_source": "evaluation/datasets/pointmap_source.py",
    "raw_observations": "evaluation/datasets/raw_observations.py",
    "raw_inputs": "evaluation/datasets/raw_inputs.py",
    "__init__": "__init__.py",
    "action_codec": "representation/action_codec.py",
    "action_codec_factory": "representation/action_codec_factory.py",
    "action_codec_variants": "representation/action_codec_variants.py",
    "action_decoder": "representation/action_decoder.py",
    "action_marker_metrics": "representation/action_marker_metrics.py",
    "action_synthetic": "representation/action_synthetic.py",
    "action_timing": "representation/action_timing.py",
    "action_warmstart": "inference/action_warmstart.py",
    "auxiliary": "models/auxiliary.py",
    "cache_compatibility": "data/cache_compatibility.py",
    "campaign_model": "models/campaign_model.py",
    "campaign_modes": "training/campaign_modes.py",
    "checkpoints": "training/checkpoints.py",
    "compiled_rmsnorm": "models/compiled_rmsnorm.py",
    "dataset": "data/robodojo/dataset.py",
    "deploy": "inference/deploy.py",
    "evaluation_config": "evaluation/datasets/evaluation_config.py",
    "evaluation_dataset": "evaluation/datasets/evaluation_dataset.py",
    "evaluation_memory": "evaluation/datasets/evaluation_memory.py",
    "evaluation_pointmap_contract": "evaluation/admission/evaluation_pointmap_contract.py",
    "framewise_adaln": "models/framewise_adaln.py",
    "fvd_metrics": "evaluation/metrics/fvd_metrics.py",
    "idm_condition_noise": "models/idm_condition_noise.py",
    "inference": "inference/loader.py",
    "inference_execution": "inference/inference_execution.py",
    "inference_precision": "inference/inference_precision.py",
    "inference_profiles.__init__": "inference/profiles/__init__.py",
    "inference_profiles.compiled": "inference/profiles/compiled.py",
    "inference_profiles.default": "inference/profiles/default.py",
    "inference_profiles.low_precision": "inference/profiles/low_precision.py",
    "inference_vae": "inference/inference_vae.py",
    "latent_cache": "data/latent_cache.py",
    "memory_sequence": "models/memory_sequence.py",
    "memory_serving": "inference/memory_serving.py",
    "mode_prompts": "data/mode_prompts.py",
    "model": "models/model.py",
    "native_compile": "inference/native_compile.py",
    "observed_kv": "inference/observed_kv.py",
    "pointmap_auxiliary": "models/pointmap_auxiliary.py",
    "pointmap_dataset": "data/pointmap_dataset.py",
    "pointmap_decode": "representation/pointmap_decode.py",
    "pointmap_evaluation": "evaluation/metrics/pointmap_evaluation.py",
    "pointmap_geometry": "representation/pointmap_geometry.py",
    "pointmap_metrics": "evaluation/metrics/pointmap_metrics.py",
    "pointmap_model": "models/pointmap_model.py",
    "pointmap_sequence": "models/pointmap_sequence.py",
    "robodojo_hue": "data/robodojo/robodojo_hue.py",
    "robodojo_rgb_color": "data/robodojo/robodojo_rgb_color.py",
    "robodojo_variants": "data/robodojo/robodojo_variants.py",
    "robotwin_action_targets": "data/robotwin/robotwin_action_targets.py",
    "robotwin_adapter": "data/robotwin/robotwin_adapter.py",
    "robotwin_appearance": "data/augmentation/robotwin_appearance.py",
    "robotwin_appearance_training": "data/robotwin/robotwin_appearance_training.py",
    "robotwin_clean_spatial": "data/augmentation/robotwin_clean_spatial.py",
    "robotwin_color_jitter": "data/augmentation/robotwin_color_jitter.py",
    "robotwin_rand_appearance_training": "data/robotwin/robotwin_rand_appearance_training.py",
    "robotwin_rand_geometry": "data/augmentation/robotwin_rand_geometry.py",
    "robotwin_selection": "data/robotwin/robotwin_selection.py",
    "robotwin_spatial_training": "data/robotwin/robotwin_spatial_training.py",
    "robotwin_streams": "data/robotwin/robotwin_streams.py",
    "robotwin_streams_producer": "data/robotwin/robotwin_streams_producer.py",
    "robotwin_text": "data/robotwin/robotwin_text.py",
    "robotwin_training": "data/robotwin/robotwin_training.py",
    "sequence": "models/sequence.py",
    "source_layout": "data/source_layout.py",
    "stage_evaluation": "evaluation/metrics/stage_evaluation.py",
    "stage_metrics": "evaluation/metrics/stage_metrics.py",
    "text_cache": "inference/text_cache.py",
    "training": "training/trainer.py",
    "training_schedule": "training/training_schedule.py",
    "window_memory": "data/robodojo/window_memory.py",
    "window_observation": "data/augmentation/window_observation.py",
    "window_observation_training": "data/augmentation/window_observation_training.py",
    "window_rgb_color": "data/augmentation/window_rgb_color.py"
}


def source_path(logical_stem):
    """Resolve one explicit current source, never old flat files or Data/before."""
    if logical_stem not in _SOURCE_FILES:
        raise ValueError(f"Unknown logical source: {logical_stem!r}")
    target = _PACKAGE_ROOT / _SOURCE_FILES[logical_stem]
    resolved = target.resolve(strict=True)
    if resolved != target or not resolved.is_relative_to(_PACKAGE_ROOT) or not resolved.is_file():
        raise ValueError(f"Source must be its real packaged file: {logical_stem!r}")
    relative = Path(_SOURCE_FILES[logical_stem]).with_suffix('')
    module_name = 'uniwave.' + '.'.join(relative.parts)
    if module_name.endswith('.__init__'):
        module_name = module_name[:-len('.__init__')]
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        origin = getattr(loaded, '__file__', None)
        if origin is None or Path(origin).resolve(strict=True) != resolved:
            raise ValueError(f"Loaded source differs from packaged file: {module_name}")
    return resolved


def repo_root():
    """The real source checkout/runtime root containing this package's src/."""
    root = _PACKAGE_ROOT.parent.parent
    if (root / 'src' / 'uniwave').resolve(strict=True) != _PACKAGE_ROOT:
        raise ValueError("Source package is not rooted in src/uniwave")
    return root


def source_relative_path(logical_stem):
    return source_path(logical_stem).relative_to(repo_root()).as_posix()
