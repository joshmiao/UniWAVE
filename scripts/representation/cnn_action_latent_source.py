"""Strict complete Action latent sources for the normal CNN pixel decoder."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

import hashlib
import json
from pathlib import Path


def complete_action_latents(source, cache_root, vae_path, *, codec_metadata,
                            source_identity=None, expected_episodes=3500):
    if Path(source).suffix == '.json':
        from scripts.representation.cnn_source_provider import kind
        if kind(source) != 'robotwin' or source_identity is not None:
            raise ValueError('JSON Action reuse requires the bound RoboTwin source')
        from scripts.representation.robotwin_cnn_source import complete_action_latents as robotwin_latents
        return robotwin_latents(source, cache_root, vae_path)
    if not source_identity:
        raise ValueError('Dojo Action reuse requires an explicit source identity')
    from uniwave.representation.action_codec_factory import make_action_codec, codec_renderer_config
    from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset, digest_json
    from uniwave.data.latent_cache import StreamLatentCache
    codec = make_action_codec(codec_metadata, require_metadata=True)
    if codec.pack_size != 4:
        raise ValueError('Dojo Action reuse requires pack4 command timing')
    dataset = RoboDojoActionImageDataset(dataset_root=source, split='all',
        val_set_proportion=0, horizon=32, action_video_freq_ratio=4,
        sample_stride=1, action_keyframe_stride=1, boundary_policy='error',
        expected_episodes=expected_episodes, require_text=False,
        source_identity_path=source_identity, renderer_config=codec_renderer_config(codec))
    cache_root = Path(cache_root).resolve()
    # No compatibility exception exists for Action. This requires full coverage,
    # exact EEF source, renderer, timing, tail policy and dataset implementation.
    cache = StreamLatentCache(cache_root, dataset, 'action')
    contract = json.loads((cache_root/'contract.json').read_text())
    manifest = cache.manifest
    if (contract.get('stream_contract') != manifest['stream_contract']
            or contract.get('stream_fingerprint') != digest_json(manifest['stream_contract'])
            or contract.get('sample_shape') != manifest['sample_shape']
            or contract.get('samples') != manifest['samples']
            or contract.get('dtype') != manifest['dtype']
            or contract.get('vae_sha256') != manifest.get('vae_sha256')):
        raise ValueError('Action producer contract differs from its complete manifest')
    digest = hashlib.sha256()
    with Path(vae_path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(chunk)
    if contract['vae_sha256'] != digest.hexdigest():
        raise ValueError('Latent cache VAE differs from pixel decode VAE')
    offsets = {}; start = 0
    for eid in dataset.episode_ids:
        offsets[eid] = start
        start += dataset.episodes[eid]['length']
    if start != len(dataset):
        raise ValueError('Action latent episode offsets do not cover the dataset')
    return cache, offsets
