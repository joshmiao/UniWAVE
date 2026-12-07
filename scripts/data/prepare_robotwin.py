"""Prepare explicit RoboTwin geometry, episode selection and language bindings."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
from uniwave.data.latent_cache import publish_json
from uniwave.data.robotwin.robotwin_selection import load_selection, load_task_mapping


def pin(path):
    path = Path(path).expanduser().resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def bind_protocol(args):
    protocol = json.loads(args.template.read_text())
    for index, ref in enumerate(protocol['reference_files']):
        path = args.reference_root / Path(ref['path']).name
        if index >= 2 and not path.exists():
            # Historical derivation sources are provenance; FK reads config/URDF.
            continue
        actual = pin(path)
        if actual['sha256'] != ref['sha256']:
            raise ValueError(f'Pinned embodiment reference differs: {path}')
        ref.update(actual)
    publish_json(args.output, protocol)


def selection(args):
    ids = json.loads(args.episode_ids.read_text())
    if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) or ids != sorted(set(ids)):
        raise ValueError('Provide a sorted unique JSON list of verified Clean episode IDs')
    parent = json.loads(args.parent_source.read_text())
    load_task_mapping(args.mapping_source, parent['episodes'], clean_episode_ids=ids)
    if not set(ids).issubset({row['episode_index'] for row in parent['episodes']}):
        raise ValueError('Selected episode absent from parent')
    value = {'purpose': 'verified_clean', 'episode_ids': ids,
             'parent_source': pin(args.parent_source), 'mapping_source': pin(args.mapping_source)}
    publish_json(args.output, value)
    load_selection(args.output, args.parent_source)


def subset_identity(args):
    source = json.loads(args.source.read_text())
    selected, binding = load_selection(args.selection, args.parent_source)
    ids = {r['episode_index'] for r in selected}
    if args.complement:
        parent = json.loads(args.parent_source.read_text())
        selected = [r for r in parent['episodes'] if r['episode_index'] not in ids]
        ids = {r['episode_index'] for r in selected}
    if not ids.issubset({r['episode_index'] for r in source['episodes']}):
        raise ValueError('Selection is outside source inventory')
    source['episodes'] = [r for r in source['episodes'] if r['episode_index'] in ids]
    if source['episodes'] != selected:
        raise ValueError('Selection episode lengths differ')
    def selected_file(name):
        return int(Path(name).stem.removeprefix('episode_')) in ids
    source['source_files'] = {k: v for k, v in source['source_files'].items() if selected_file(k)}
    if 'source_parquet_sha256' in source:
        source['source_parquet_sha256'] = {k: v for k, v in source['source_parquet_sha256'].items() if selected_file(k)}
    if args.complement:
        source['excluded_clean_selection'] = pin(args.selection)
    else:
        source['selected_episode_source'] = pin(args.selection)
        source['selected_episode_binding'] = binding
    publish_json(args.output, source)


def text_inventory(args):
    import pyarrow.parquet as pq
    root = args.dataset_root.resolve()
    tasks = root / 'meta/tasks.jsonl'
    offsets, hashes = [], []
    digest = hashlib.sha256()
    with tasks.open('rb') as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            row = json.loads(line)
            if row['task_index'] != len(offsets):
                raise ValueError('Task IDs must be contiguous and ordered')
            offsets.append(offset)
            hashes.append(hashlib.sha256(row['task'].encode()).hexdigest())
            digest.update(line)
    source = json.loads(args.source.read_text())
    if Path(source['dataset_root']).resolve() != root or source['stream'] != 'action':
        raise ValueError('Use the matching numeric source identity')
    used = set()
    for name, expected in source['source_files'].items():
        path = root / name
        stat = path.stat()
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise ValueError('Numeric source changed')
        table = pq.read_table(path, columns=['task_index'])
        used.update(map(int, table['task_index'].to_numpy()))
    if not used or min(used) < 0 or max(used) >= len(offsets):
        raise ValueError('Numeric task IDs are absent from task metadata')
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / 'task_offsets.npy', np.asarray(offsets, dtype=np.int64))
    np.save(args.output / 'task_text_sha256.npy', np.asarray(hashes, dtype='S64'))
    np.save(args.output / 'used_task_ids.npy', np.asarray(sorted(used), dtype=np.int64))
    publish_json(args.output / 'summary.json', {'tasks_file_sha256': digest.hexdigest(),
                 'tasks': len(offsets), 'used_tasks': len(used), 'source': pin(args.source)})


def cnn_binding(args):
    publish_json(args.output, {key: pin(getattr(args, key)) for key in ('source_identity', 'target_protocol', 'renderer')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('bind-protocol')
    a.add_argument('--template', type=Path, required=True)
    a.add_argument('--reference-root', type=Path, required=True)
    a = sub.add_parser('select-clean')
    a.add_argument('--episode-ids', type=Path, required=True)
    a.add_argument('--mapping-source', type=Path, required=True)
    a.add_argument('--parent-source', type=Path, required=True)
    a = sub.add_parser('subset-identity')
    a.add_argument('--source', type=Path, required=True)
    a.add_argument('--selection', type=Path, required=True)
    a.add_argument('--complement', action='store_true', help='Select exact parent All minus Clean for Randomized sources')
    a.add_argument('--parent-source', type=Path, required=True)
    a = sub.add_parser('text-inventory')
    a.add_argument('--dataset-root', type=Path, required=True)
    a.add_argument('--source', type=Path, required=True)
    a = sub.add_parser('cnn-binding')
    for key in ('source-identity', 'target-protocol', 'renderer'):
        a.add_argument('--' + key, type=Path, required=True)
    for parser in sub.choices.values():
        parser.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists; select a new destination')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    {'bind-protocol': bind_protocol, 'select-clean': selection, 'subset-identity': subset_identity,
     'text-inventory': text_inventory, 'cnn-binding': cnn_binding}[args.command](args)


if __name__ == '__main__':
    main()
