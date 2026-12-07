"""Independent RGB/action latent caches with stable window and VAE contracts."""
from collections import OrderedDict
from functools import partial, lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler


def stream_contract(dataset, stream):
    if dataset.contract.get('source_format') == 'lerobot-v21':
        if stream not in ('rgb', 'pointmap', 'action') or stream != dataset.stream:
            raise ValueError('Source stream differs from requested cache')
        return json.loads(json.dumps(dataset.contract['stream_source']))
    if stream not in ('rgb', 'action'):
        raise ValueError('Expected rgb or action stream')
    keys = ('dataset_root', 'metadata_sha256', 'split', 'split_seed', 'val_set_proportion',
            'episodes', 'excluded_episode_ids', 'horizon', 'ratio', 'sample_stride',
            'max_samples', 'source_parquet_sha256', 'source_videos', 'no_padding',
            'tail_policy', 'padding_mask_basis', 'implementation_sha256')
    value = {key: dataset.contract[key] for key in keys}
    value.update(schema='uniwave-v2-stream-source-v1', stream=stream)
    if stream == 'rgb':
        value['rgb_preprocess'] = dataset.contract['rgb_preprocess']
    else:
        for key in ('renderer_config', 'codec_sha256', 'action_keyframe_stride',
                    'action_keyframe_command_indices', 'action_timing_sha256', 'eef_order'):
            value[key] = dataset.contract[key]
        value['labels'] = 'initial=observation.state[t];future[i]=action[min(t+i,episode_length-1)]'
    return json.loads(json.dumps(value))


def publish_json(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f'Refusing symlink output: {path}')
    temporary = path.with_name(path.name + f'.partial.{uuid.uuid4().hex}')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cached_file_digest(path, root, verify=False):
    """One digest per immutable file stat identity, shared by encoding ranks."""
    from uniwave.data.robodojo.dataset import file_sha256
    path = Path(path).resolve(strict=True)
    def identity():
        stat = path.stat()
        return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                'ctime_ns': stat.st_ctime_ns, 'device': stat.st_dev, 'inode': stat.st_ino}
    cache = Path(root) / 'fingerprints'
    cache.mkdir(exist_ok=True)
    key = hashlib.sha256(str(path).encode()).hexdigest()
    receipt = cache / (key + '.json')
    with (cache / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = identity()
        if receipt.exists() and not verify:
            saved = json.loads(receipt.read_text())
            if saved.get('stat') == before and len(saved.get('sha256', '')) == 64:
                return saved['sha256']
        digest = file_sha256(path)
        if identity() != before:
            raise ValueError('VAE file changed while hashing')
        publish_json(receipt, {'stat': before, 'sha256': digest})
        return digest



@lru_cache(maxsize=2)
def _load_hardlink_audit(path, expected_sha256):
    """Load a separately pinned audit; never reinterpret an old cache manifest."""
    import stat as stat_module
    source = Path(path)
    if not source.is_absolute() or not stat_module.S_ISREG(source.lstat().st_mode):
        raise ValueError('Hardlink audit must be an absolute regular file')
    encoded = source.read_bytes()
    if hashlib.sha256(encoded).hexdigest() != expected_sha256:
        raise ValueError('Hardlink audit digest mismatch')
    audit = json.loads(encoded)
    if (audit.get('schema') != 'uniwave-hardlink-content-audit-v1'
            or audit.get('complete') is not True
            or audit.get('verification') != 'all-listed-shards-original-manifest-sha256'):
        raise ValueError('Incomplete hardlink content audit')
    if not audit.get('audited_filesystem_fsids') or not all(
            isinstance(value, int) for value in audit['audited_filesystem_fsids']):
        raise ValueError('Missing audited filesystem identities')
    reverse = {}
    for source_path, row in audit['files'].items():
        target = row.get('target')
        if target in reverse:
            reverse[target] = None
        else:
            reverse[target] = (source_path, row)
    audit['_verified_reverse_targets'] = reverse
    return audit


def _audited_hardlink_ctime(path, receipt, current):
    """Accept only the exact post-link stat whose bytes matched the old SHA."""
    import stat as stat_module
    audit_path = os.environ.get('UNIWAVE_HARDLINK_AUDIT')
    audit_sha = os.environ.get('UNIWAVE_HARDLINK_AUDIT_SHA256')
    if not audit_path or not audit_sha:
        return False
    audit = _load_hardlink_audit(audit_path, audit_sha)
    row = audit['files'].get(str(path))
    peer = row.get('target') if row else None
    if row is None:
        match = audit['_verified_reverse_targets'].get(str(path))
        if match is None:
            return False
        peer, row = match

    if not row or row.get('original_shard_receipt') != receipt:
        return False
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_nlink')
    expected = row.get('postlink_stat')
    source = path.lstat()
    target_path = Path(peer)
    target = target_path.lstat()
    filesystem = os.statvfs(path).f_fsid
    current_stat = [getattr(current, field) for field in fields]
    return (stat_module.S_ISREG(source.st_mode) and stat_module.S_ISREG(target.st_mode)
            and source.st_nlink >= 2
            and filesystem == os.statvfs(target_path).f_fsid
            and filesystem in audit['audited_filesystem_fsids']
            and isinstance(expected, list) and len(expected) == len(fields)
            and current_stat[1:] == expected[1:]
            and all([getattr(value, field) for field in fields] == current_stat
                    for value in (source, target)))


def inspect_shard(root, receipt, sample_shape, *, verify_hash=False):
    """Check structure/stat cheaply; hash only when explicitly auditing bytes."""
    name = receipt['path']
    path = Path(root) / name
    if Path(name).name != name or path.is_symlink():
        raise ValueError('Invalid shard path')
    stat = path.stat()
    checksum = receipt.get('sha256', '')
    if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
        raise ValueError('Invalid shard checksum receipt')
    if stat.st_size != receipt['bytes']:
        raise ValueError(f'Shard size mismatch: {path}')
    for key in ('mtime_ns', 'ctime_ns'):
        if key in receipt and getattr(stat, 'st_' + key) != receipt[key]:
            if key == 'ctime_ns' and _audited_hardlink_ctime(path, receipt, stat):
                continue
            raise ValueError(f'Shard changed since publication: {path}')
    shape = [receipt['stop'] - receipt['start'], *sample_shape]
    if receipt['shape'] != shape or shape[0] <= 0:
        raise ValueError('Shard range/shape mismatch')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if (not isinstance(array, np.memmap) or list(array.shape) != shape or array.dtype != np.uint16
            or not array.flags.c_contiguous or array.offset + array.nbytes != stat.st_size):
        raise ValueError(f'Shard header mismatch: {path}')
    if verify_hash:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != receipt['sha256']:
            raise ValueError(f'Shard digest mismatch: {path}')
    return array


class StreamLatentCache:
    def __init__(self, root, dataset, stream, max_open_shards=4):
        from uniwave.data.robodojo.dataset import digest_json
        from uniwave.data.cache_location import resolve_cache_location, record_cache_location
        self.logical_root = Path(root)
        self.root, manifest_bytes, self.location_admission = resolve_cache_location(root, stream)
        if manifest_bytes is None:
            manifest_bytes = (self.root / 'manifest.json').read_bytes()
        self.manifest = json.loads(manifest_bytes)
        from uniwave.data.structural_relocation import relocation_context, admit_cache_relocation
        relocation = relocation_context()
        self.structural_admission = None
        m = self.manifest
        contract = stream_contract(dataset, stream)
        expected_shape = [48, 1 + dataset.horizon // (4 * dataset.ratio), 24, 20]
        same_source = (m.get('stream_contract') == contract
                       and m.get('stream_fingerprint') == digest_json(contract))
        if relocation is not None and (not same_source or any(
                e['manifest']['path'] == str(self.root / 'manifest.json') for e in relocation['entries'])):
            self.structural_admission = admit_cache_relocation(
                relocation, self.root, m, hashlib.sha256(manifest_bytes).hexdigest(),
                contract, kind='stream', source=dataset)
            same_source = True
        elif not same_source and stream == 'rgb':
            from uniwave.data.structural_relocation import require_structural_front
            require_structural_front()
        self.consumer_contract = contract
        self.producer_contract = m.get('stream_contract')
        if (m.get('schema') != 'uniwave-v2-stream-latents-v1' or m.get('stream') != stream
                or not same_source
                or m.get('sample_shape') != expected_shape or m.get('dtype') != 'bfloat16_uint16'
                or m.get('samples') != len(dataset) or not m.get('complete')):
            raise ValueError(f'{stream} cache source/shape/coverage mismatch')
        cursor = 0
        for shard in m['shards']:
            if shard['start'] != cursor or shard['stop'] <= cursor:
                raise ValueError('Noncontiguous stream cache')
            cursor = shard['stop']
        if cursor != len(dataset):
            raise ValueError('Stream cache coverage mismatch')
        self.ends = np.array([row['stop'] for row in m['shards']])
        self.open = OrderedDict()
        self.max_open_shards = max_open_shards
        if self.max_open_shards < 1:
            raise ValueError('max_open_shards must be positive')
        from uniwave.data.structural_relocation import record_verified_cache
        record_verified_cache(self.structural_admission)
        record_cache_location(self.location_admission)

    def __getitem__(self, index):
        if self.location_admission is not None and self.location_admission.get('identity_only'):
            raise ValueError(f'Identity-only cache root requested payload: {self.logical_root}')
        ordinal = int(np.searchsorted(self.ends, index, side='right'))
        shard = self.manifest['shards'][ordinal]
        if ordinal not in self.open:
            self.open[ordinal] = inspect_shard(self.root, shard, self.manifest['sample_shape'])
            if len(self.open) > self.max_open_shards:
                self.open.popitem(last=False)
        self.open.move_to_end(ordinal)
        value = torch.from_numpy(self.open[ordinal][index - shard['start']].copy()).view(torch.bfloat16)
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite {self.manifest["stream"]} latent at index {index}')
        return value

    def __getstate__(self):
        state = self.__dict__.copy()
        state['open'] = OrderedDict()
        return state


class ShardRangeSampler(Sampler):
    def __init__(self):
        self.start = self.stop = 0

    def set_range(self, start, stop):
        self.start, self.stop = start, stop

    def __iter__(self):
        return iter(range(self.start, self.stop))

    def __len__(self):
        return self.stop - self.start


def worker_init(worker_id, threads):
    del worker_id
    torch.set_num_threads(threads)


def make_encoding_loader(dataset, batch_size, workers, device, prefetch_factor=2, worker_threads=1):
    kwargs = dict(batch_size=batch_size, num_workers=workers, sampler=ShardRangeSampler(),
                  pin_memory=str(device).startswith('cuda'))
    if workers:
        kwargs.update(prefetch_factor=prefetch_factor, persistent_workers=True,
                      multiprocessing_context='spawn',
                      worker_init_fn=partial(worker_init, threads=worker_threads))
    return DataLoader(dataset, **kwargs)
