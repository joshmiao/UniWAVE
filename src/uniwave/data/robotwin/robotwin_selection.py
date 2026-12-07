"""Explicit episode selection; parent identities stay immutable."""
import hashlib,json
from pathlib import Path

def load_task_mapping(path, parent_episodes, *, clean_episode_ids=None):
    """Validate the exact 50-task source map, independently of Clean membership.

    Relative task-map references resolve beside the mapping JSON. This validates
    declared task ranges; it never infers Clean IDs from positions in a range.
    """
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    reference = value.get('task_map')
    tasks = value.get('tasks')
    if not isinstance(reference, dict) or not {'path', 'sha256'} <= reference.keys() or not isinstance(tasks, list):
        raise ValueError('Task mapping requires task_map {path, sha256} and tasks list')
    task_path = Path(reference['path'])
    if not task_path.is_absolute():
        task_path = path.parent / task_path
    raw = task_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('Task episode map changed')
    source_tasks = json.loads(raw).get('tasks')
    if not isinstance(source_tasks, dict) or len(source_tasks) != 50 or len(tasks) != 50:
        raise ValueError('Task mapping requires exactly 50 named source tasks')
    by_episode, names = {}, set()
    for row in tasks:
        if not isinstance(row, dict) or not {'task', 'task_episode_start', 'task_episode_end'} <= row.keys():
            raise ValueError('Each task mapping row requires task and inclusive episode bounds')
        name, start, end = row['task'], row['task_episode_start'], row['task_episode_end']
        if not isinstance(name, str) or name in names or name not in source_tasks:
            raise ValueError('Task mapping has duplicate or unknown task')
        if type(start) is not int or type(end) is not int or start < 0 or end < start:
            raise ValueError('Task mapping requires ordered nonnegative integer bounds')
        source = source_tasks[name]
        if not isinstance(source, dict) or source.get('episode_start') != start or source.get('episode_end') != end:
            raise ValueError('Task ranges differ from pinned source task map')
        names.add(name)
        for episode in range(start, end + 1):
            if episode in by_episode:
                raise ValueError('Task mapping contains overlapping episode ranges')
            by_episode[episode] = name
    expected = {row['episode_index'] for row in parent_episodes}
    if len(expected) != len(parent_episodes) or set(by_episode) != expected:
        raise ValueError('Task map does not cover exact parent episode population')
    provenance = value.get('release_provenance', {})
    if 'clean_ids_file' in provenance:
        clean_path = path.parent / provenance['clean_ids_file']
        clean_raw = clean_path.read_bytes()
        if hashlib.sha256(clean_raw).hexdigest() != provenance.get('clean_ids_sha256'):
            raise ValueError('Accepted Clean episode list changed')
        if clean_episode_ids is not None and clean_episode_ids != json.loads(clean_raw):
            raise ValueError('Clean IDs differ from the accepted released selection')
    return by_episode

def load_selection(path, parent_path):
    raw=Path(path).read_bytes(); value=json.loads(raw)
    ref=value['parent_source']
    parent_raw=Path(parent_path).read_bytes()
    if Path(ref['path']).resolve()!=Path(parent_path).resolve() or hashlib.sha256(parent_raw).hexdigest()!=ref['sha256']:
        raise ValueError('Selection parent source differs')
    ids=value['episode_ids']
    if not ids or any(type(e) is not int for e in ids) or ids!=sorted(set(ids)):
        raise ValueError('Selection requires sorted unique integer episode_ids')
    mapping=value['mapping_source']; mapping_raw=Path(mapping['path']).read_bytes()
    if hashlib.sha256(mapping_raw).hexdigest()!=mapping['sha256']:
        raise ValueError('Selection mapping source changed')
    if value.get('purpose') not in ('verified_clean','subset-plumbing'):
        raise ValueError('Selection purpose required')
    parent=json.loads(parent_raw); rows={r['episode_index']:r for r in parent['episodes']}
    if value['purpose'] == 'verified_clean':
        load_task_mapping(mapping['path'], parent['episodes'], clean_episode_ids=ids)
    if any(e not in rows for e in ids): raise ValueError('Selected episode absent from parent')
    selected=[rows[e] for e in ids]
    binding={'selection_sha256':hashlib.sha256(raw).hexdigest(),'parent_source':ref,'mapping_source':mapping,'purpose':value['purpose'],'episode_ids':ids,
             'selected_episodes':len(ids),'selected_real_starts':sum(r['length'] for r in selected),
             'parent_episodes':len(parent['episodes']),'parent_real_starts':sum(r['length'] for r in parent['episodes'])}
    return selected,binding

def prefix_index(rows):
    offsets={}; end=0
    for row in rows:
        eid=row['episode_index']
        if eid in offsets or row['length']<=0: raise ValueError('Invalid episode population')
        offsets[eid]=end;end+=row['length']
    return offsets,end

def select_pixel_view(plan,manifest,selection_path):
    rows,binding=load_selection(selection_path,plan['source_identity']['path'])
    if binding['parent_source']!=plan['source_identity']: raise ValueError('Pixel plan parent source binding differs')
    ids=set(binding['episode_ids']); episodes=[e for e in plan['episodes'] if e['episode'] in ids]
    if {e['episode']:e['commands'] for e in episodes}!={r['episode_index']:r['length'] for r in rows}:
        raise ValueError('Selected pixel episode coverage differs')
    view=dict(plan);view['episodes']=episodes;view['selection']=binding
    n=sum(e['windows'] for e in episodes)
    if n!=sum(e in ids for e,s in plan['windows']): raise ValueError('Pixel window coverage differs')
    view.update(window_count=n,unique_commands=sum(e['commands'] for e in episodes),command_occurrences=n*32,patch_count=n*(plan['patch_count']//plan['window_count']))
    selected=dict(manifest);selected['_selection_ids']=sorted(ids);selected['_parent_windows']=plan['windows']
    selected['_selected_shard_ordinals']={ordinal for ordinal,receipt in enumerate(manifest['shards'])
        if any(e in ids for e,s in plan['windows'][receipt['start']:receipt['stop']])}
    return view,selected

def selected_shard(receipt,images,manifest):
    if '_selection_ids' not in manifest: return receipt,images
    ids=set(manifest['_selection_ids']);windows=manifest['_parent_windows'][receipt['start']:receipt['stop']]
    keep=[i for i,(e,s) in enumerate(windows) if e in ids]
    result=dict(receipt);result['_selected_windows']=[windows[i] for i in keep]
    result['_selected_global_indices']=[receipt['start']+i for i in keep]
    return result,images[keep]
