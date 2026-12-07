"""Shared verified original RoboTwin task/T5 lookup; training cache semantics retained."""
from pathlib import Path
import hashlib,json
import torch
import numpy as np
from uniwave.data.robodojo.dataset import PROMPT,digest_json

def context_for_task(self, task_id):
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

class RoboTwinTextCache:
    def __init__(self, root, text_root, inventory, limit=4):
        self.root=Path(root); self.text_limit=limit; self.require_text=True
        from collections import OrderedDict
        from uniwave.data.robotwin.robotwin_training import file_digest
        self.texts=OrderedDict()
        require_text=True
        self.text_root = Path(text_root).resolve()
        self.text_inventory = Path(inventory).resolve()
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

    def context(self, task_id):
        return context_for_task(self, task_id)
