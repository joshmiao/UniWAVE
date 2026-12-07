"""Exact inference text contexts: bounded dynamic cache or authoritative preload.

Loaded inference instances cache dynamic contexts by default. Authoritative
preload stays explicit. Neither route changes prompts or creates a hidden T5
encoder. Preload-only misses fail clearly.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path

import torch


def load_policy_contexts(binding, directory):
    """Read the original complete Policy manifest and its SHA-bound BF16 data."""
    from uniwave.data.mode_prompts import read_policy_encoder_identity
    from uniwave.data.robodojo.dataset import PROMPT
    identity = read_policy_encoder_identity(binding)
    root = Path(directory).resolve(strict=True)
    raw = (root / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != identity['source_policy_manifest']['sha256']:
        raise ValueError('Policy context manifest differs from the native encoder identity')
    manifest = json.loads(raw)
    encoder = {k: v for k, v in manifest['contract'].items() if k != 'prompts'}
    if (manifest.get('schema') != 'uniwave-v2-text-v2' or manifest.get('complete') is not True
            or manifest.get('native_prompt') != PROMPT or manifest.get('context_len') != 128
            or encoder != identity['encoder_contract']):
        raise ValueError('Policy context encoder/tokenizer/length/dtype contract differs')
    result = {}
    for entry in manifest['entries']:
        prompt = entry['prompt']
        if prompt in result or prompt not in manifest['contract']['prompts']:
            raise ValueError('Duplicate or foreign full Policy prompt')
        path = (root / entry['path']).resolve(strict=True)
        if not path.is_relative_to(root): raise ValueError('Policy payload escapes its manifest directory')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['sha256']: raise ValueError('Policy context payload SHA differs')
        payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        context, mask = payload['context'], payload['mask']
        if (context.shape != (128, 4096) or context.dtype != torch.bfloat16
                or mask.shape != (128,) or mask.dtype != torch.bool or not torch.isfinite(context).all()):
            raise ValueError('Expected exact native Policy BF16[128,4096]/bool[128]')
        result[prompt] = (context, mask)
    if set(result) != set(manifest['contract']['prompts']) or len(result) != manifest['tasks']:
        raise ValueError('Policy manifest does not cover every declared prompt exactly')
    return result, identity


class PromptContextCache:
    def __init__(self, model, *, encoder_identity, preloaded=None, max_entries=8):
        if not isinstance(encoder_identity, str) or not encoder_identity or type(max_entries) is not int or max_entries < 1:
            raise ValueError('Explicit encoder/tokenizer identity and a positive bounded capacity required')
        self.model, self.encoder_identity, self.preloaded = model, encoder_identity, preloaded
        self.original_encode = model.encode_prompt
        self.max_entries, self.entries = max_entries, OrderedDict()
        self.hits = self.misses = 0
        if preloaded is not None and (model.text_encoder is not None or model.tokenizer is not None or model.torch_dtype != torch.bfloat16):
            raise ValueError('Authoritative BF16 preload uses load_text_encoder=False; no mixed implicit encoder route')

    def signature(self):
        model = self.model
        if model.training or torch.is_grad_enabled(): raise ValueError('Text cache is inference-only, eval/no-grad required')
        if self.preloaded is not None:
            return (self.encoder_identity, str(model.device), model.torch_dtype)
        encoder, tokenizer = model.text_encoder, model.tokenizer
        if encoder is None or tokenizer is None or encoder.training:
            raise ValueError('Dynamic cache misses require the original eval text encoder/tokenizer')
        parameters = tuple((id(p), p._version, p.dtype, p.device) for p in encoder.parameters())
        autocast = tuple((torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind))
                         for kind in ("cpu", "cuda"))
        return (self.encoder_identity, id(encoder), id(tokenizer), tokenizer.seq_len, tokenizer.clean,
                id(tokenizer.tokenizer), len(tokenizer.tokenizer), parameters, str(model.device), model.torch_dtype, autocast)

    def cached_encode(self, prompt):
        model = self.model
        prompts = (prompt,) if isinstance(prompt, str) else tuple(prompt)
        if not prompts or any(not isinstance(p, str) for p in prompts): raise ValueError('Nonempty complete prompt strings required')
        key = (self.signature(), prompts)
        if key in self.entries:
            self.hits += 1
            pair = self.entries.pop(key)
        else:
            self.misses += 1
            if self.preloaded is None:
                context, mask = self.original_encode(prompt)
            else:
                if any(p not in self.preloaded for p in prompts):
                    raise ValueError('Prompt absent from authoritative preload; no T5 encoder was loaded')
                context = torch.stack([self.preloaded[p][0] for p in prompts]).to(model.device)
                mask = torch.stack([self.preloaded[p][1] for p in prompts]).to(model.device)
            pair = context.detach().clone(), mask.detach().clone()
        self.entries[key] = pair
        while len(self.entries) > self.max_entries: self.entries.popitem(last=False)
        return pair[0].clone(), pair[1].clone()

    @contextmanager
    def installed(self):
        model, original = self.model, self.model.encode_prompt
        self.original_encode = original
        if getattr(model, '_prompt_context_cache', None) is not None: raise RuntimeError('Text cache already installed')
        encode = self.cached_encode
        model._prompt_context_cache, model.encode_prompt = self, encode
        try: yield self
        finally:
            model.encode_prompt = original
            del model._prompt_context_cache
            self.entries.clear()


def install_default_text_cache(model):
    """Private per-loaded-model cache; no encoder creation or implicit preload."""
    import threading
    from functools import wraps
    original = getattr(model, "encode_prompt", None)
    encoder, tokenizer = getattr(model, "text_encoder", None), getattr(model, "tokenizer", None)
    if (original is None or encoder is None or tokenizer is None
            or getattr(model, "_prompt_context_cache", None) is not None):
        return
    if getattr(model, "_default_text_cache", None) is not None:
        raise RuntimeError("Default text cache is already installed")
    cache = PromptContextCache(model, encoder_identity="loaded-instance-encoder-tokenizer", max_entries=8)
    lock = threading.RLock()
    @wraps(original)
    @torch.no_grad()
    def encode(prompt):
        if (model.training or getattr(getattr(model, "dit", None), "training", False)
                or model.text_encoder.training or getattr(model, "_prompt_context_cache", None) is not None):
            return original(prompt)
        if not lock.acquire(blocking=False):
            raise RuntimeError("Concurrent text encoding on one model is unsupported")
        try:
            return cache.cached_encode(prompt)
        finally:
            lock.release()
    model.encode_prompt = encode
    model._default_text_cache = cache
