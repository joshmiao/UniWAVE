"""Bound RoboTwin numerics for the normal all-command pixel-cache CLI."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from uniwave.data.robotwin.robotwin_adapter import NumericEpisodeReader, URDFKinematics, read_target_protocol
from uniwave.representation.action_codec_factory import make_action_codec
from uniwave.representation.action_timing import ActionTiming


def binding(source):
    config = json.loads(Path(source).read_text())
    for key in ('source_identity', 'target_protocol', 'renderer'):
        ref = config[key]
        if hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest() != ref['sha256']:
            raise ValueError('CNN source binding changed: ' + key)
    return config


def bound_codec(source):
    config = binding(source)
    renderer = json.loads(Path(config['renderer']['path']).read_text())
    codec = make_action_codec(renderer)
    return codec, ActionTiming(32, 4 // codec.pack_size)


def inventory(source):
    config = binding(source)
    return config, json.loads(Path(config['source_identity']['path']).read_text())


def source_signatures(source):
    config, data = inventory(source)
    root = Path(data['dataset_root'])
    # Numeric receipts are already accepted; bind original stat without rehashing
    # every parquet at each worker startup. Current episode reader checks its SHA.
    files = [{'path': str(root / name), 'bytes': stat[0], 'mtime_ns': stat[1]}
             for name, stat in sorted(data['source_files'].items())]
    for name in ('meta/info.json', 'meta/episodes.jsonl', 'meta/tasks.jsonl', 'task_episode_map.json'):
        path = root / name; stat = path.stat()
        files.append({'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    for key in ('source_identity', 'target_protocol', 'renderer'):
        path = Path(config[key]['path']); stat = path.stat()
        files.append({'path': str(path), 'bytes': stat.st_size,
                      'mtime_ns': stat.st_mtime_ns})
    path = Path(source); stat = path.stat()
    files.append({'path': str(path), 'bytes': stat.st_size,
                  'mtime_ns': stat.st_mtime_ns})
    return files


def prepare_numeric_metadata(source):
    _, data = inventory(source)
    root = Path(data['dataset_root'])
    tasks = {row['task']: row['task_index'] for row in map(json.loads,
             (root / 'meta/tasks.jsonl').read_text().splitlines())}
    metadata = {row['episode_index']: row for row in map(json.loads,
                (root / 'meta/episodes.jsonl').read_text().splitlines())}
    return {row['episode_index']: {'action': range(row['length']),
            'task': tasks[metadata[row['episode_index']]['tasks'][0]]}
            for row in data['episodes']}


class NumericEpisodes(Mapping):
    def __init__(self, source):
        config, self.inventory = inventory(source)
        self.root = Path(self.inventory['dataset_root'])
        self.metadata = prepare_numeric_metadata(source)
        self.protocol = read_target_protocol(config['target_protocol']['path'])
        self.fk = URDFKinematics(self.protocol['reference_files'][1]['path'])
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.metadata)

    def __iter__(self):
        return iter(self.metadata)

    def __getitem__(self, episode):
        if episode not in self.cache:
            name = f'data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet'
            reader = NumericEpisodeReader(self.root / name, self.fk,
                self.protocol['arms'],
                expected_sha256=self.inventory['source_parquet_sha256'][name],
                expected_stat=self.inventory['source_files'][name])
            if len(reader.state) != len(self.metadata[episode]['action']):
                raise ValueError('Episode length changed')
            self.cache[episode] = {'action': torch.from_numpy(reader.eef_targets),
                                  'state': torch.from_numpy(reader.eef_state),
                                  'task': self.metadata[episode]['task']}
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        self.cache.move_to_end(episode)
        return self.cache[episode]


def numeric_episodes(source):
    return NumericEpisodes(source)


def complete_action_latents(source, cache_root, vae_path):
    from uniwave.data.robotwin.robotwin_action_targets import RoboTwinActionStreamDataset
    from uniwave.data.latent_cache import StreamLatentCache
    config, data = inventory(source)
    renderer = json.loads(Path(config['renderer']['path']).read_text())
    dataset = RoboTwinActionStreamDataset(data['dataset_root'],
        config['source_identity']['path'], config['target_protocol']['path'],
        renderer, sample_stride=1)
    dataset.horizon, dataset.ratio = 32, 4
    cache = StreamLatentCache(cache_root, dataset, 'action')
    contract = json.loads((Path(cache_root) / 'contract.json').read_text())
    digest = hashlib.sha256()
    with Path(vae_path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    if contract['vae_sha256'] != digest.hexdigest():
        raise ValueError('Latent cache VAE differs from pixel decode VAE')
    # Reader enforces full complete manifest and exact source/renderer contract.
    offsets = {}; start = 0
    for row in data['episodes']:
        offsets[row['episode_index']] = start
        start += row['length']
    return cache, offsets


def require_geometry(configuration, sigma):
    if configuration not in ('O4', 'ortho_pack4') or sigma != 3:
        raise ValueError('Bound RoboTwin renderer requires O4/ortho_pack4 and sigma3')
