"""Explicit physical cache relocation without changing training semantics.

Receipts are pinned, exact-root mappings. Only shard publication ctime may
change between the retained logical manifest and its physical copy. Validation
is cached at construction; sample reads retain the ordinary shard checks.
"""
from functools import lru_cache
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import time

RECEIPT_ENV = 'UNIWAVE_CACHE_LOCATION_RECEIPT'
SHA_ENV = RECEIPT_ENV + '_SHA256'
AUDIT_ENV = 'UNIWAVE_CACHE_LOCATION_AUDIT_DIR'
SCHEMA = 'uniwave-cache-location-v1'


def _require(ok, message):
    if not ok:
        raise ValueError('Cache location: ' + message)


def _absolute(path):
    p = Path(path)
    _require(p.is_absolute() and os.path.normpath(str(p)) == str(p), 'canonical absolute path required')
    return p


def _regular(ref):
    _require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}, 'pinned reference required')
    p = _absolute(ref['path'])
    _require(p.resolve() == p and p.is_file() and not p.is_symlink(), 'regular reference required: ' + str(p))
    raw = p.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'reference SHA differs: ' + str(p))
    return raw


def equivalent_manifests(logical, physical):
    """Require the complete scientific manifest, allowing only shard ctime."""
    before, after = copy.deepcopy(logical), copy.deepcopy(physical)
    _require(before.get('complete') is True and after.get('complete') is True,
             'complete manifests required')
    for manifest in (before, after):
        _require(isinstance(manifest.get('shards'), list) and manifest['shards'], 'shards required')
        for shard in manifest['shards']:
            name = shard.get('path')
            _require(isinstance(name, str) and Path(name).name == name, 'invalid shard name')
            digest = shard.get('sha256')
            _require(isinstance(digest, str) and len(digest) == 64
                     and all(c in '0123456789abcdef' for c in digest), 'shard SHA required')
            _require(type(shard.get('ctime_ns')) is int, 'shard publication ctime required')
            shard.pop('ctime_ns')
    _require(before == after, 'manifest differs beyond shard ctime')


@lru_cache(maxsize=8)
def _context(path, digest):
    ref = dict(path=path, sha256=digest)
    value = json.loads(_regular(ref))
    _require(value.get('schema') == SCHEMA and value.get('status') == 'accepted', 'unaccepted receipt')
    evidence = value.get('evidence', {})
    _require(set(evidence) == {'registrations', 'copy_verification', 'source_manifest'}, 'complete evidence required')
    for record in evidence.values():
        _regular(record)
    sources = value.get('reader_sources', [])
    expected = {str(Path(__file__).resolve()), str(Path(__file__).resolve().with_name('latent_cache.py'))}
    _require(len(sources) == 2 and {r['path'] for r in sources} == expected, 'reader source identity differs')
    for record in sources:
        _regular(record)
    source_manifest = json.loads(_regular(evidence['source_manifest']))
    _require(source_manifest.get('target') == str(Path(__file__).resolve().parents[3]), 'source manifest runtime differs')
    entries = value.get('entries')
    _require(isinstance(entries, list) and entries, 'mapping entries required')
    streams = value.get('mapped_streams')
    _require(isinstance(streams, list) and streams
             and len(streams) == len(set(streams))
             and set(streams) == {e.get('stream') for e in entries}, 'mapped stream registry differs')
    logical, physical = set(), set()
    for entry in entries:
        left, right = _absolute(entry['logical_root']), _absolute(entry['physical_root'])
        _require(str(left) not in logical and str(right) not in physical and left != right,
                 'duplicate or self mapping')
        _require(entry.get('stream') in ('rgb', 'action', 'pointmap'), 'invalid stream')
        _require(entry['physical_manifest']['path'] == str(right / 'manifest.json'), 'physical manifest/root differs')
        _require(entry.get('logical_manifest_path') == str(left / 'manifest.json'), 'logical manifest/root differs')
        logical.add(str(left)); physical.add(str(right))
    _require(not logical.intersection(physical), 'chained mappings are forbidden')
    identity = set()
    for entry in value.get('identity_only_roots', []):
        root = str(_absolute(entry['logical_root']))
        _require(root not in logical and root not in identity, 'duplicate identity-only root')
        _require(entry.get('stream') in streams and entry['manifest']['path'] == str(Path(root) / 'manifest.json'),
                 'identity-only manifest/root/stream differs')
        identity.add(root)
    return value


@lru_cache(maxsize=128)
def _mapped(path, digest, logical_root, stream):
    context = _context(path, digest)
    matches = [e for e in context['entries'] if e['logical_root'] == logical_root]
    _require(len(matches) == 1 and matches[0]['stream'] == stream, 'exact logical root/stream not registered')
    entry = matches[0]
    root = _absolute(entry['physical_root'])
    _require(root.is_dir() and root.resolve() == root and not root.is_symlink(), 'physical root must be a real directory')
    # logical_manifest is an owned retained small snapshot, not the old HDD file.
    before = json.loads(_regular(entry['logical_manifest']))
    raw = _regular(entry['physical_manifest'])
    after = json.loads(raw)
    _require(before.get('stream') == stream and after.get('stream') == stream, 'manifest stream differs')
    equivalent_manifests(before, after)
    admission = dict(schema=SCHEMA, receipt=dict(path=path, sha256=digest),
                     logical_root=logical_root, physical_root=str(root),
                     logical_manifest=entry['logical_manifest'],
                     logical_manifest_path=entry['logical_manifest_path'],
                     physical_manifest=entry['physical_manifest'], stream=stream,
                     source_manifest=context['evidence']['source_manifest'], reader_sources=context['reader_sources'])
    return root, raw, admission


def resolve_cache_location(root, stream):
    """Return physical root, optional validated manifest bytes, provenance."""
    path, digest = os.environ.get(RECEIPT_ENV), os.environ.get(SHA_ENV)
    _require(bool(path) == bool(digest), 'receipt requires path and SHA')
    if not path:
        return Path(root).resolve(), None, None
    context = _context(path, digest)
    if not Path(root).is_absolute() and stream not in context['mapped_streams']:
        return Path(root).resolve(), None, None
    logical = str(_absolute(root))
    identities = [e for e in context.get('identity_only_roots', []) if e['logical_root'] == logical]
    if identities:
        entry = identities[0]
        _require(entry['stream'] == stream, 'identity-only stream differs')
        physical = Path(root).resolve()
        raw = _regular(entry['manifest'])
        _require(bool(os.environ.get(AUDIT_ENV)), 'identity-only caches require an audit directory')
        admission = dict(schema=SCHEMA, receipt=dict(path=path, sha256=digest),
                         logical_root=logical, physical_root=str(physical),
                         identity_only=True, manifest=entry['manifest'], stream=stream,
                         source_manifest=context['evidence']['source_manifest'], reader_sources=context['reader_sources'])
        return physical, raw, admission
    matched = any(e['logical_root'] == logical for e in context['entries'])
    # Unmapped streams retain their established behavior; a mapped stream must
    # select an exact registered root, never silently fall back to a slow source.
    if not matched and stream not in context['mapped_streams']:
        return Path(root).resolve(), None, None
    _require(bool(os.environ.get(AUDIT_ENV)), 'mapped caches require an audit directory')
    return _mapped(path, digest, logical, stream)


def record_cache_location(admission):
    """Record each accepted cache construction once, never during batch reads."""
    if admission is None:
        return
    directory = _absolute(os.environ[AUDIT_ENV])
    _require(directory.exists() and directory.is_dir() and directory.resolve() == directory,
             'audit directory must be an existing real directory')
    event = dict(admission, pid=os.getpid(), hostname=socket.gethostname(), observed_unix=time.time())
    proc = Path('/proc/self/stat')
    event['start_ticks'] = proc.read_text().rsplit(')', 1)[1].split()[19] if proc.exists() else None
    event['boot_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    name = f"{event['hostname']}_{event['pid']}_{event['start_ticks']}.jsonl"
    target = directory / name
    _require(not target.is_symlink(), 'audit output may not be a symlink')
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, 'O_NOFOLLOW', 0), 0o644)
    try:
        raw = (json.dumps(event, sort_keys=True) + '\n').encode()
        _require(os.write(fd, raw) == len(raw), 'incomplete audit record')
    finally:
        os.close(fd)
    logging.getLogger(__name__).info('Cache location logical=%s physical=%s receipt=%s',
                                    admission['logical_root'], admission['physical_root'], admission['receipt'])
