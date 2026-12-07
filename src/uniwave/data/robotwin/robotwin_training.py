"""LeRobot v2.1 training joins: same real start, cached independent streams, FK labels."""
from pathlib import Path
from collections import OrderedDict
import hashlib, json

import numpy as np, torch
from uniwave.data.robotwin.robotwin_adapter import NumericEpisodeReader, window_indices
from uniwave.data.robotwin.robotwin_action_targets import RoboTwinActionStreamDataset
from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset
from uniwave.data.latent_cache import StreamLatentCache
from uniwave.data.robodojo.dataset import PROMPT, digest_json


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def read_task_indices(path, expected_sha256, expected_stat):
    """Read original per-frame task IDs from the same verified numeric source."""
    import io
    import pyarrow.parquet as pq
    path = Path(path)
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if ([before.st_size, before.st_mtime_ns] != expected_stat
            or [after.st_size, after.st_mtime_ns] != expected_stat
            or hashlib.sha256(raw).hexdigest() != expected_sha256):
        raise ValueError('Task-index numeric source SHA/stat changed')
    return np.asarray(pq.read_table(io.BytesIO(raw), columns=['task_index'],
                                  use_threads=False)['task_index'].to_numpy(), dtype=np.int64)

class RoboTwinLatentDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        dataset_root,
        source_identity_path,
        rgb_cache_dir,
        action_cache_dir,
        text_embedding_cache_dir,
        target_protocol,
        renderer_config,
        *,
        pointmap_cache_dir=None,
        pointmap_contract=None,
        text_inventory,
        expected_episodes=27500,
        sample_stride=1,
        max_samples=None,
        tail_policy='fastwam_repeat_last',
        rgb_variant=0,
        episode_ids=None,
        context_source=None,
        base_stream_dataset_provider=None,
        require_text=True,
        max_open_shards=4,
        numeric_episode_cache_size=128,
        text_cache_size=4,
        require_rgb_override=False,
        rgb_source_identity_path=None,
    ):
        if type(require_rgb_override) is not bool:
            raise ValueError('Explicit boolean RGB override mode required')
        if require_rgb_override:
            if rgb_cache_dir is not None or rgb_source_identity_path is None:
                raise ValueError('RGB override mode requires null parent cache and explicit source inventory')
        elif rgb_source_identity_path is not None:
            raise ValueError('RGB reference inventory is only valid in explicit override mode')
        self.require_rgb_override = require_rgb_override
        self.root = Path(dataset_root).resolve()
        self.horizon = 32
        self.ratio = 4
        self.action_video_freq_ratio = 4
        self.action_keyframe_stride = 1
        self.sample_stride = sample_stride
        self.tail_policy = tail_policy
        if episode_ids is not None:
            raise ValueError('Use an explicit matching source inventory for subsets; no implicit filters')
        if numeric_episode_cache_size < 1 or text_cache_size < 1:
            raise ValueError('Positive bounded cache limits required')
        self.numeric_limit = numeric_episode_cache_size
        self.text_limit = text_cache_size
        self.readers = OrderedDict()
        self.texts = OrderedDict()
        self.require_text = require_text
        self.action = RoboTwinActionStreamDataset(self.root, source_identity_path, target_protocol, renderer_config, max_samples=max_samples, sample_stride=sample_stride, tail_policy=tail_policy)
        self.action.horizon = 32
        self.action.ratio = 4
        self.episode_ids = self.action.episode_ids
        self.excluded_episode_ids = []
        self.rows = self.action.rows
        self.ends = self.action.ends
        self.codec = self.action.codec
        if expected_episodes is not None and len(self.episode_ids) != expected_episodes:
            raise ValueError('Explicit training episode count differs')
        self.sources = {'action': self.action}
        self.caches = {'action': StreamLatentCache(action_cache_dir, self.action, 'action', max_open_shards)}
        stream_dataset = RoboTwinStreamDataset
        if base_stream_dataset_provider is not None:
            from hydra.utils import get_class
            stream_dataset = get_class(base_stream_dataset_provider)
        for stream, cache in [('rgb', rgb_cache_dir), ('pointmap', pointmap_cache_dir)]:
            if cache is None:
                continue
            cache = Path(cache).resolve()
            source = cache / 'source_identity.json'
            if not source.exists():
                raise FileNotFoundError('Normal stream source_identity.json required: ' + str(source))
            ds = stream_dataset(self.root, source, stream, variant=rgb_variant, pointmap_contract=pointmap_contract, max_samples=max_samples, sample_stride=sample_stride, tail_policy=tail_policy)
            if ds.rows != self.rows or len(ds) != len(self.action):
                raise ValueError('Cross-stream episode/start population differs')
            self.sources[stream] = ds
            self.caches[stream] = StreamLatentCache(cache, ds, stream, max_open_shards)
        if require_rgb_override:
            reference = Path(rgb_source_identity_path).resolve()
            reference_sha = file_digest(reference)
            ds = stream_dataset(self.root, reference, 'rgb', variant=rgb_variant,
                                max_samples=max_samples, sample_stride=sample_stride,
                                tail_policy=tail_policy)
            if ds.rows != self.rows or len(ds) != len(self.action):
                raise ValueError('RGB reference episode/start population differs')
            if file_digest(reference) != reference_sha:
                raise ValueError('RGB reference inventory changed during admission')
            self.sources['rgb'] = ds
            vae_ids = {cache.manifest.get('vae_sha256') for cache in self.caches.values()}
            if len(vae_ids) != 1 or not next(iter(vae_ids)):
                raise ValueError('Override parent Action/PM VAE identities differ or are missing')
        elif 'rgb' not in self.caches:
            raise ValueError('Training requires matched RGB and Action latent caches')
        self.text_root = Path(text_embedding_cache_dir).resolve()
        self.text_inventory = Path(text_inventory).resolve()
        self.task_offsets = np.load(self.text_inventory / 'task_offsets.npy', mmap_mode='r')
        self.text_summary = json.loads((self.text_inventory / 'summary.json').read_text())
        self.tasks_path = self.root / 'meta/tasks.jsonl'
        self.task_hashes = np.load(self.text_inventory / 'task_text_sha256.npy', mmap_mode='r')
        stat = self.tasks_path.stat()
        self.tasks_stat = [stat.st_size, stat.st_mtime_ns]
        if hashlib.sha256(self.tasks_path.read_bytes()).hexdigest() != self.text_summary['tasks_file_sha256']:
            raise ValueError('Task language source changed')
        self.text_entries = {}
        self.text_identity = {'require_text': require_text, 'inventory_sha256': {name: file_digest(self.text_inventory / name) for name in ['summary.json', 'task_offsets.npy', 'task_text_sha256.npy', 'used_task_ids.npy']}}
        if require_text:
            manifest_bytes = (self.text_root / 'manifest.json').read_bytes()
            manifest = json.loads(manifest_bytes)
            if not isinstance(manifest.get('contract'), dict) or not manifest['contract']:
                raise ValueError('Normal T5 encoder contract missing')
            self.text_identity.update(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), encoder_contract_sha256=digest_json(manifest['contract']), context_len=manifest.get('context_len'), native_prompt=manifest.get('native_prompt'))
            if manifest.get('schema') != 'uniwave-v2-text-v2' or not manifest.get('complete') or manifest.get('native_prompt') != PROMPT or (manifest.get('context_len') != 128):
                raise ValueError('Normal complete T5 manifest required')
            for entry in manifest['entries']:
                prompt = entry['prompt']
                key = hashlib.sha256(prompt.encode()).hexdigest()
                if key in self.text_entries:
                    raise ValueError('Duplicate T5 prompt identity')
                path = Path(entry['path'])
                if path.is_absolute() or '..' in path.parts or (not path.name.startswith(key + '.t5_len128.')):
                    raise ValueError('Foreign T5 tensor path')
                self.text_entries[key] = entry
        self.contract = {
            'source_format': 'lerobot-v21',
            'dataset_root': str(self.root),
            'sampling_fingerprint': self.action.contract['sampling_fingerprint'],
            'streams': {k: v.contract['stream_source'] for k, v in self.sources.items()},
            'tasks_file_sha256': self.text_summary['tasks_file_sha256'],
            'text_identity': self.text_identity,
            'text_semantics': 'original task_index at real window start',
            'target_semantics': 'official world FK drive target, not measured EEF',
            'tail_policy': tail_policy,
        }
        if require_rgb_override:
            raw_source = dict(self.sources['rgb'].contract['stream_source'])
            raw_source.pop('rgb_preprocess', None)
            self.contract['streams']['rgb'] = raw_source
            self.contract['rgb_override'] = {
                'required': True, 'role': 'raw_source_reference_only',
                'source_inventory_sha256': reference_sha,
            }
        self.fingerprint = digest_json(self.contract)

    def __len__(self):
        return len(self.action)

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ordinal = int(np.searchsorted(self.ends, index, side='right'))
        return (self.rows[ordinal], int(index - (self.ends[ordinal - 1] if ordinal else 0)) * self.sample_stride)

    def _reader(self, row):
        ep = row['episode_index']
        if ep not in self.readers:
            rel = f'data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet'
            inv = self.action.numeric_inventory
            reader = NumericEpisodeReader(self.root / rel, self.action.fk, self.action.protocol['arms'], expected_sha256=inv['source_parquet_sha256'][rel], expected_stat=inv['source_files'][rel])
            reader.task_indices = read_task_indices(self.root / rel, inv['source_parquet_sha256'][rel], inv['source_files'][rel])
            if len(reader.task_indices) != row['length']:
                raise ValueError('Task-index episode length differs')
            if len(reader.state) != row['length']:
                raise ValueError('Numeric episode length differs')
            self.readers[ep] = reader
            if len(self.readers) > self.numeric_limit:
                self.readers.popitem(last=False)
        self.readers.move_to_end(ep)
        return self.readers[ep]

    def _context(self, task_id):
        if not 0 <= task_id < len(self.task_offsets):
            raise ValueError('Foreign task index')
        with self.tasks_path.open('rb') as handle:
            import os
            stat = os.fstat(handle.fileno())
            if [stat.st_size, stat.st_mtime_ns] != self.tasks_stat:
                raise ValueError('Task source changed after dataset construction')
            handle.seek(int(self.task_offsets[task_id]))
            row = json.loads(handle.readline())
        if row['task_index'] != task_id or hashlib.sha256(row['task'].encode()).hexdigest() != self.task_hashes[task_id].decode():
            raise ValueError('Task offset/text identity differs')
        prompt = PROMPT.format(task=row['task'])
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest not in self.text_entries:
            raise ValueError('Original used language missing from complete T5 manifest')
        if digest not in self.texts:
            entry = self.text_entries[digest]
            path = self.text_root / entry['path']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('T5 tensor SHA differs')
            import io
            value = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
            context = value['context']
            mask = value['mask'].bool()
            if context.shape != (128, 4096) or context.dtype != torch.bfloat16 or mask.shape != (128,) or (not torch.isfinite(context).all()):
                raise ValueError('Invalid normal T5 tensor')
            self.texts[digest] = (context, mask)
            if len(self.texts) > self.text_limit:
                self.texts.popitem(last=False)
        self.texts.move_to_end(digest)
        context, mask = self.texts[digest]
        return (context.clone(), mask.clone())

    def __getitem__(self, index):
        return self.get_item(index)

    def get_item(self, index, *, rgb_cache=None, rgb_index=None, pointmap_cache=None, pointmap_index=None):
        if self.require_rgb_override and (rgb_cache is None or rgb_index is None):
            raise ValueError('Explicit RGB override cache and index required for every item')
        row, start = self.locate(index)
        reader = self._reader(row)
        window = reader.window(start, self.tail_policy)
        result = {
            'idx': int(index),
            'episode_index': row['episode_index'],
            'frame_index': start,
            'action': torch.from_numpy(window['action'].copy()),
            'proprio': torch.from_numpy(window['proprio'].copy()),
            'action_is_pad': torch.from_numpy(window['action_is_pad'].copy()),
            'image_is_pad': torch.from_numpy(window['image_is_pad'].copy()),
            'proprio_is_pad': torch.from_numpy(window['proprio_is_pad'].copy()),
            'video_latents': (self.caches['rgb'] if rgb_cache is None else rgb_cache)[index if rgb_index is None else rgb_index],
            'action_image_latents': self.caches['action'][index],
        }
        if 'pointmap' in self.caches:
            result['pointmap_latents'] = (self.caches['pointmap'] if pointmap_cache is None else pointmap_cache)[index if pointmap_index is None else pointmap_index]
        if self.require_text:
            result['context'], result['context_mask'] = self._context(int(reader.task_indices[start]))
        return result

    def __getstate__(self):
        import copy
        value = self.__dict__.copy()
        value['readers'] = OrderedDict()
        value['texts'] = OrderedDict()
        value['caches'] = {key: copy.copy(cache) for key, cache in self.caches.items()}
        for cache in value['caches'].values():
            cache.open = OrderedDict()
        return value


class RoboTwinSelectedLatentDataset(torch.utils.data.Dataset):
    """Five RGB variants of explicit episodes, sharing immutable All targets."""
    def __init__(self, *, selection_path, rgb_variant_cache_dirs, **parent_kwargs):
        from uniwave.data.robotwin.robotwin_selection import load_selection,prefix_index
        if parent_kwargs.get('max_samples') is not None or parent_kwargs.get('sample_stride',1)!=1 or parent_kwargs.get('episode_ids') is not None or parent_kwargs.get('rgb_variant',0)!=0:
            raise ValueError('Selected view requires intact stride1 variant0 parent')
        self.base=RoboTwinLatentDataset(**parent_kwargs)
        self.rows,self.selection=load_selection(selection_path,parent_kwargs['source_identity_path'])
        if set(rgb_variant_cache_dirs)!={'0','1','2','3','4'}: raise ValueError('Exactly five RGB variant cache paths required')
        if Path(rgb_variant_cache_dirs['0']).resolve()!=Path(parent_kwargs['rgb_cache_dir']).resolve(): raise ValueError('Variant0 must reuse parent cache')
        self.ends=np.cumsum([r['length'] for r in self.rows]);self.starts_per_variant=int(self.ends[-1])
        self.parent_offsets,_=prefix_index(self.base.rows); self.variant_offsets={0:self.parent_offsets};self.rgb_caches={0:self.base.caches['rgb']}
        streams={}; cache_bindings={}
        for variant in range(5):
            cache=Path(rgb_variant_cache_dirs[str(variant)]).resolve()
            if variant:
                ds=RoboTwinStreamDataset(self.base.root,cache/'source_identity.json','rgb',variant=variant,sample_stride=1,tail_policy=self.base.tail_policy)
                if ds.rows!=self.rows: raise ValueError('Variant selected episode/start population differs')
                parent_source=self.base.sources['rgb'].source_files
                if any(parent_source.get(k)!=v for k,v in ds.source_files.items()): raise ValueError('Variant RGB source differs from parent')
                self.rgb_caches[variant]=StreamLatentCache(cache,ds,'rgb',parent_kwargs.get('max_open_shards',4))
                self.variant_offsets[variant],_=prefix_index(ds.rows)
            else: ds=self.base.sources['rgb']
            streams[str(variant)]=ds.contract['stream_source']
            cache_bindings[str(variant)]={name:file_digest(cache/name) for name in ('manifest.json','contract.json','source_identity.json')}
        self.episode_ids=self.selection['episode_ids'];self.excluded_episode_ids=[]
        self.contract={**self.base.contract,'parent':self.base.contract,'parent_cache_bindings':{k:{name:file_digest(Path(cache.root)/name) for name in ('manifest.json','contract.json')} for k,cache in self.base.caches.items()},'selection':self.selection,'rgb_variants':streams,'rgb_cache_bindings':cache_bindings,'samples':len(self)}
        self.fingerprint=digest_json(self.contract)
        for name in ('horizon','ratio','action_video_freq_ratio','action_keyframe_stride','sample_stride','tail_policy','codec'):
            setattr(self,name,getattr(self.base,name))
    def __len__(self): return 5*self.starts_per_variant
    def locate_selected(self,index):
        if not 0<=index<len(self): raise IndexError(index)
        variant,local=divmod(index,self.starts_per_variant);ordinal=int(np.searchsorted(self.ends,local,side='right'))
        row=self.rows[ordinal];start=int(local-(self.ends[ordinal-1] if ordinal else 0))
        return variant,row,start
    def __getitem__(self,index):
        variant,row,start=self.locate_selected(index);eid=row['episode_index']
        result=self.base.get_item(self.parent_offsets[eid]+start,rgb_cache=self.rgb_caches[variant],rgb_index=self.variant_offsets[variant][eid]+start)
        result['idx']=int(index);result['rgb_variant']=variant
        return result

    def __getstate__(self):
        import copy
        value=self.__dict__.copy()
        value['rgb_caches']={k:copy.copy(v) for k,v in self.rgb_caches.items()}
        for cache in value['rgb_caches'].values(): cache.open=OrderedDict()
        return value
