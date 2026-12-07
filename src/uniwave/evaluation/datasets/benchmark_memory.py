"""Optional portable raw Memory2 roles; NumPy only, no model or latent cache."""
import hashlib
import io
import json
from pathlib import Path
import numpy as np


class MemoryCompanion:
    def __init__(self, benchmark, companion_root=None):
        self.benchmark = benchmark
        self.root = Path(companion_root or benchmark.root).resolve()
        top = json.loads((self.root/'index.json').read_text())
        reference = top.get('memory_companions', {}).get('raw_memory2_v1')
        if not reference:
            raise ValueError('raw_memory2_v1 companion is absent; base training windows have no past RGB')
        self.manifest = json.loads(self.bytes(reference))
        if self.manifest.get('status') not in ('COMPLETE_LOCAL','COMPLETE'):
            raise ValueError('Memory companion is incomplete')
        self.rows = {r['sample_id']:r for r in self.manifest['training_rows']}
        if len(self.rows) != 700:
            raise ValueError('Complete fixed700 companion required')

    def bytes(self, reference, verify=True):
        rel = Path(reference['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe companion asset path')
        p = (self.root/rel).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError('Companion asset escaped root')
        data = p.read_bytes()
        if len(data) != reference['bytes'] or (verify and hashlib.sha256(data).hexdigest() != reference['sha256']):
            raise ValueError('Companion asset size/SHA mismatch')
        return data

    def memory(self, sample_id, verify=True):
        b = self.benchmark
        if b.subset == 'collected680':
            # Existing v1 memory assets already cover all collected branches.
            value = b._base_memory(sample_id, verify)
            value['rgb'] = value['rgb'].copy()
            if not value['valid'][1]:
                value['rgb'][:,1] = value['rgb'][:,0]
            return {**value, 'input_track':'raw_memory2_v1',
                    'invalid_recent':'duplicate own source tick0, valid=false; independent raw1 encoding'}
        if b.subset != 'training_full700' or sample_id not in self.rows:
            raise ValueError('Unknown companion sample')
        row = self.rows[sample_id]
        if row['training_metadata'] != b.samples[sample_id]['files']['metadata']:
            raise ValueError('Memory metadata identity differs from base sample')
        extra = None
        if row['payload']:
            with np.load(io.BytesIO(self.bytes(row['payload'],verify)),allow_pickle=False) as z:
                if z.files != ['memory_rgb']:
                    raise ValueError('Unexpected companion NPZ members')
                extra = z['memory_rgb']
            if extra.dtype != np.uint8 or extra.shape != (len(row['new_boundary_ticks']),3,480,640,3):
                raise ValueError('Unexpected companion RGB layout')
        roles = []
        for role in row['roles']:
            if role['source'] == 'existing_window_rgb':
                images = np.stack([b.arrays(sample_id,'rgb_'+c,verify)['rgb'][role['window_rgb_index']]
                                   for c in ('head','left_wrist','right_wrist')])
            elif role['source'] == 'companion_npz' and extra is not None:
                images = extra[role['companion_array_index']]
            else:
                raise ValueError('Undefined Memory role source')
            roles.append(images.copy())
        return {'rgb':np.stack(roles,axis=1),'valid':np.asarray(row['valid'],dtype=bool),
                'source_ticks':np.asarray(row['source_ticks'],dtype=np.int64),
                'window_control_tick':row['window_control_tick'],'input_track':'raw_memory2_v1',
                'history_source':'original_episode_exact_source_frames',
                'encoding':'Each of the two roles independently raw1->latent1; never encode a two-frame video'}
