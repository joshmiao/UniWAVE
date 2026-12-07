"""Explicit real/synthetic numeric provider dispatch for the existing cache CLI."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

from pathlib import Path
import hashlib, json, numpy as np, torch
from collections.abc import Mapping
from uniwave.representation.action_synthetic import codec_from_metadata, digest
from uniwave.representation.action_timing import ActionTiming
SCHEMA = 'uniwave-synthetic-cnn-source-v1'

def kind(source):
    r = json.loads(Path(source).read_text())
    if r.get('schema') == SCHEMA:
        return 'synthetic'
    if all((k in r for k in ('source_identity', 'target_protocol', 'renderer'))):
        return 'robotwin'
    raise ValueError('unknown CNN JSON source kind/schema')

def binding(source):
    r = json.loads(Path(source).read_text())
    assert kind(source) == 'synthetic'
    for k in ('renderer', 'numerics', 'sample_metadata'):
        ref = r[k]
        if hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest() != ref['sha256']:
            raise ValueError('synthetic source binding changed: ' + k)
    renderer = codec_from_metadata(json.loads(Path(r['renderer']['path']).read_text()))
    identity = r['identity']
    expected = digest({'codec': renderer.metadata(), 'recipe': identity['recipe'], 'seed': identity['seed'], 'split': identity['split'], 'count': r['count']})
    if identity['codec'] != json.loads(json.dumps(renderer.metadata())) or identity['count'] != r['count'] or identity['corpus_id'] != expected:
        raise ValueError('synthetic codec/recipe/seed/count identity differs')
    return r

def bound_codec(source):
    if kind(source) == 'robotwin':
        from scripts.representation.robotwin_cnn_source import bound_codec as real
        return real(source)
    r = binding(source)
    codec = codec_from_metadata(json.loads(Path(r['renderer']['path']).read_text()))
    return (codec, ActionTiming(32, 4 // codec.pack_size))

def require_geometry(configuration, sigma, source):
    if kind(source) == 'robotwin':
        codec, _ = bound_codec(source)
        # Legacy sources store renderer kwargs, newer ones may store the complete
        # metadata envelope. Validate every supplied field without requiring the
        # old sources to grow new fields; read_plan checks full resolved identity.
        from uniwave.representation.action_codec_factory import make_action_codec
        config = binding_robotwin_renderer(source)
        make_action_codec(config)
        variant = codec.metadata().get('projection_variant', 'canonical')
        if variant not in ('canonical', 'cyclic_equal', 'cyclic_weighted'):
            raise ValueError('Unsupported bound RoboTwin renderer variant')
        allowed = ('O4', 'ortho_pack4')
        if configuration not in allowed or sigma != codec.config.sigma_pixels or codec.pack_size != 4:
            raise ValueError('Bound RoboTwin renderer configuration/sigma mismatch')
        return
    codec, _ = bound_codec(source)
    if configuration != 'synthetic_ortho_pack4' or sigma != codec.config.sigma_pixels:
        raise ValueError('synthetic configuration/sigma mismatch')


def binding_robotwin_renderer(source):
    from scripts.representation.robotwin_cnn_source import binding as real_binding
    return json.loads(Path(real_binding(source)['renderer']['path']).read_text())

def source_signatures(source):
    if kind(source) == 'robotwin':
        from scripts.representation.robotwin_cnn_source import source_signatures as real
        return real(source)
    r = binding(source)
    paths = [Path(source)] + [Path(r[k]['path']) for k in ('renderer', 'numerics', 'sample_metadata')]
    return [{'path': str(p.resolve()), 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in paths]

class SyntheticEpisodes(Mapping):

    def __init__(self, source):
        r = binding(source)
        self.config = r
        self.array = np.load(r['numerics']['path'], allow_pickle=False, mmap_mode='r')
        self.rows = json.loads(Path(r['sample_metadata']['path']).read_text())
        self.ids = {v['id']: i for i, v in enumerate(self.rows)}
        if len(self.ids) != r['count'] or self.array.shape != (r['count'], 33, 16) or self.array.dtype != np.float32:
            raise ValueError('synthetic IDs/shape/count mismatch')
        expected = r['identity']
        if expected['split'] not in ('train', 'diagnostic') or not all((k.startswith('synthetic:' + expected['split'] + ':' + expected['corpus_id'] + ':') for k in self.ids)):
            raise ValueError('synthetic split/corpus identity mismatch')

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __getitem__(self, key):
        a = np.array(self.array[self.ids[key]], copy=True)
        if not np.isfinite(a).all():
            raise ValueError('nonfinite synthetic sample: ' + key)
        return {'state': torch.from_numpy(a), 'action': torch.from_numpy(a[1:]), 'task': 0}

def numeric_episodes(source):
    if kind(source) == 'robotwin':
        from scripts.representation.robotwin_cnn_source import numeric_episodes as real
        return real(source)
    return SyntheticEpisodes(source)

def prepare_numeric_metadata(source):
    if kind(source) == 'robotwin':
        from scripts.representation.robotwin_cnn_source import prepare_numeric_metadata as real
        return real(source)
    ds = SyntheticEpisodes(source)
    return {k: {'action': range(32), 'task': 0} for k in ds}
