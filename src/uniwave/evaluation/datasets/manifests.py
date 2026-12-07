"""Deterministic raw-source manifests, bound to the full source and physical sampling."""

from pathlib import Path
from collections import defaultdict
import json

def source_identity(dataset):
    from uniwave.data.robodojo.dataset import digest_json
    if getattr(dataset,'adapter_id',None):return dataset.source_identity
    contract=dataset.contract.get('base_contract',dataset.contract)
    return digest_json({key:contract[key] for key in ('dataset_root','metadata_sha256','source_parquet_sha256','source_videos')})

def sampling_binding(dataset):
    """Bind physical sampling separately from the unchanged raw source identity."""
    if getattr(dataset,'adapter_id',None):return {k:dataset.contract[k] for k in ('dataset_adapter','horizon','ratio','video_offsets','sampling','augmentation')}
    base=dataset.contract.get('base_contract',dataset.contract)
    keys=('horizon','ratio','action_keyframe_stride','sample_stride','split',
          'val_set_proportion','no_padding','tail_policy','padding_mask_basis')
    return {key:base.get(key) for key in keys}

def window_validity(dataset, episode, start):
    """Keep source availability distinct from generated-pose validity."""
    import torch
    length=dataset.episodes[episode]['length']
    if not 0 <= start < length:raise ValueError('Window starts outside its episode')
    horizon=int(dataset.contract.get('base_contract',dataset.contract)['horizon'])
    ratio=int(dataset.contract.get('base_contract',dataset.contract)['ratio'])
    return dict(action_is_pad=torch.arange(horizon)+start>=length,
        image_is_pad=torch.arange(0,horizon+1,ratio)+start>=length,
        proprio_is_pad=torch.arange(horizon+1)+start>=length)

def prepare_manifest(dataset, path, *, count=None, seed=0, allow_tail=False):
    if getattr(dataset,'adapter_id',None):return prepare_robotwin_manifest(dataset,path,count=count,seed=seed,allow_tail=allow_tail)
    path=Path(path);identity=source_identity(dataset)
    horizon=int(dataset.contract.get('base_contract',dataset.contract)['horizon'])
    if path.exists():
        value=json.loads(path.read_text())
        if (value.get('schema') not in ('uniwave-training-reconstruction-windows-v1','uniwave-training-reconstruction-windows-v2') or value.get('source_identity')!=identity
                or value.get('horizon')!=horizon or value.get('split')!='all'):
            raise ValueError('Sample protocol differs from current complete training source')
        if value['schema'].endswith('-v2'):
            if value.get('sampling_contract')!=sampling_binding(dataset):
                raise ValueError('Sample protocol sampling contract differs; explicitly rebind the manifest')
        elif sampling_binding(dataset).get('tail_policy')=='fastwam_repeat_last':
            raise ValueError('Legacy manifest needs explicit rebinding to the new tail sampling contract')
    else:
        if not count or count<1:raise ValueError('An existing sample manifest or positive --num-windows is required')
        value=dict(schema='uniwave-training-reconstruction-windows-v2',source_identity=identity,
            dataset_root=str(dataset.root),horizon=horizon,split='all',data_scope='training_data_reconstruction',
            selection_kind='complete_future',sampling_contract=sampling_binding(dataset),
            selection_seed=seed,num_windows=count,windows=choose_windows(dataset.episodes,dataset.episode_ids,horizon,count,seed))
        write_new(path,value)
    kind=value.get('selection_kind','complete_future')
    if kind not in ('complete_future','episode_tail') or (kind=='episode_tail' and not allow_tail):
        raise ValueError('Tail windows require the separate masked tail evaluator')
    if count is not None and count!=value.get('num_windows'):
        raise ValueError('Requested window count differs from the fixed manifest')
    seen=set()
    for row in value['windows']:
        key=(row['episode_index'],row['frame_index'])
        if key in seen or key[0] not in dataset.episode_ids:raise ValueError('Duplicate or excluded sample')
        seen.add(key)
        flags=window_validity(dataset,*key)
        if kind=='complete_future' and any(bool(v.any()) for v in flags.values()):
            raise ValueError('Complete-future protocol contains a padded source window')
        commands,states=dataset.numeric_window(*key)
        if commands.shape!=(horizon,16) or states.shape!=(horizon+1,16) or row['task']!=dataset.episodes[key[0]]['tasks'][0]:
            raise ValueError('Sample target shape/task differs')
    if len(seen)!=value.get('num_windows') or not seen:raise ValueError('Manifest window count differs')
    return value

ROBOTWIN_SUBSET_SCHEMA='uniwave-robotwin-raw-evaluation-subset-v1'

def robotwin_subset_value(parent,parent_reference,selection):
    """Select immutable parent rows; never sample again or renumber noise seeds."""
    if parent.get('schema') not in ('uniwave-robotwin-raw-evaluation-windows-v1',ROBOTWIN_SUBSET_SCHEMA):
        raise ValueError('Subset requires a declared RoboTwin raw parent')
    if not parent.get('windows') or parent.get('num_windows')!=len(parent['windows']):
        raise ValueError('Parent window population is inconsistent')
    if set(selection)=={'cohorts'}:
        cohorts=selection['cohorts']
        if not isinstance(cohorts,list) or not cohorts or len(set(cohorts))!=len(cohorts) or any(c not in ('clean','rand') for c in cohorts):
            raise ValueError('Explicit unique Clean/Rand cohort selection required')
        rows=[w for w in parent['windows'] if w['cohort'] in cohorts]
    elif set(selection)=={'part_index','parts'}:
        index,parts=selection['part_index'],selection['parts']
        if type(index)is not int or type(parts)is not int or not 0<=index<parts<=len(parent['windows']):
            raise ValueError('Nonempty contiguous manifest partition required')
        n=len(parent['windows']);rows=parent['windows'][n*index//parts:n*(index+1)//parts]
    else:raise ValueError('Choose either cohorts or a contiguous partition')
    if not rows or any(type(w.get('generation_seed_index'))is not int for w in rows):
        raise ValueError('Subset must preserve existing generation seed indices')
    return dict(parent,schema=ROBOTWIN_SUBSET_SCHEMA,parent_manifest=parent_reference,
        subset_selection=selection,windows=rows,num_windows=len(rows),
        num_tasks=len({w['task_name'] for w in rows}),
        cohort_windows={c:sum(w['cohort']==c for w in rows) for c in ('clean','rand') if any(w['cohort']==c for w in rows)})

def create_robotwin_subset_manifest(parent_path,output,*,cohorts=None,part_index=None,parts=None):
    import hashlib
    parent_path=Path(parent_path).resolve(strict=True);raw=parent_path.read_bytes()
    if cohorts is not None and (part_index is not None or parts is not None):
        raise ValueError('Cohort filtering and partitioning require separate parent-bound steps')
    selection={'cohorts':list(cohorts)} if cohorts is not None else dict(part_index=part_index,parts=parts)
    value=robotwin_subset_value(json.loads(raw),dict(path=str(parent_path),sha256=hashlib.sha256(raw).hexdigest()),selection)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n')
    return value

def prepare_robotwin_manifest(dataset,path,*,count,seed,allow_tail=False):
    path=Path(path)
    if path.exists():
        prior=json.loads(path.read_text())
        if prior.get('schema')==ROBOTWIN_SUBSET_SCHEMA:
            import hashlib
            if allow_tail:raise ValueError('RT subsets require complete future windows')
            ref=prior['parent_manifest'];parent_path=Path(ref['path']).resolve(strict=True)
            if parent_path==path.resolve():raise ValueError('Subset cannot be its own parent')
            raw=parent_path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError('Subset parent bytes changed')
            parent=json.loads(raw)
            parent=prepare_robotwin_manifest(dataset,parent_path,count=parent['num_windows'],seed=seed)
            value=robotwin_subset_value(parent,ref,prior['subset_selection'])
            if value!=prior or (count is not None and count!=len(value['windows'])):
                raise ValueError('Subset differs from exact validated parent rows or requested count')
            dataset.bind_manifest_sources(value)
            return value
    from uniwave.data.robodojo.dataset import digest_json
    from uniwave.data.robotwin.robotwin_streams import stat_identity
    from uniwave.data.robotwin.robotwin_adapter import CAMERAS
    import numpy as np
    count=1000 if count is None else count
    if allow_tail or type(count) is not int or count<100 or count%100 or type(seed) is not int or seed<0:
        raise ValueError('RT requires complete windows, nonnegative selection seed and count divisible by50 tasks x2 cohorts')
    pergroup=count//100
    rows=[]
    tasks=sorted(set(dataset.task_episode_map.values()))
    for ordinal,task in enumerate(tasks):
        for cohort_id,cohort in enumerate(('clean','rand')):
            eligible=sorted(ep for ep in dataset.episode_ids if dataset.task_episode_map[ep]==task and dataset.cohorts[ep]==cohort)
            if len(eligible)<pergroup or any(dataset.episodes[ep]['length']<33 for ep in eligible):
                raise ValueError('Invalid source population; do not replace short/failed episodes')
            rng=np.random.default_rng(np.random.SeedSequence([seed,ordinal,cohort_id]))
            for ep in rng.choice(eligible,pergroup,replace=False).tolist():
                start=int(rng.integers(0,dataset.episodes[ep]['length']-32))
                row=dataset.window_info(ep,start);row['generation_seed_index']=len(rows)
                refs=[]
                source_kinds=[('images','mp4')]
                if dataset.require_depth_sources:source_kinds.append(('depth_ffv1','mkv'))
                for kind,ext in source_kinds:
                    for camera in CAMERAS:
                        rel=f'videos/chunk-{ep//1000:03d}/observation.{kind}.{camera}/episode_{ep:06d}.{ext}'
                        stat=stat_identity(dataset.root/rel)
                        if kind=='images' and stat!=dataset.rgb_inventory['source_files'][rel]:raise ValueError('Native RGB stat changed')
                        refs.append({'path':rel,'stat':stat,'content_sha256':None})
                row['video_source_refs']=refs;rows.append(row)
    value={'schema':'uniwave-robotwin-raw-evaluation-windows-v1','dataset_adapter':dataset.adapter_id,
      'source_identity':dataset.source_identity,'source_contract':dataset.contract,
      'sampling_contract':sampling_binding(dataset),'selection_seed':seed,'num_windows':count,
      'num_tasks':50,'cohort_windows':{'clean':count//2,'rand':count//2},'windows':rows,
      'data_scope':'robotwin_raw_source_windows','source_label_basis':'engineering inference from accepted default conversion order and boundary checks; not official episode labels'}
    path=Path(path)
    if path.exists():
        prior=json.loads(path.read_text())
        if prior!=value:raise ValueError('Locked RoboTwin manifest differs from current exact source/window/text identities')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n')
    dataset.bind_manifest_sources(value)
    return value

def choose_windows(episodes, eligible_ids, horizon, count, seed):
    """Round-robin tasks, unique episodes, deterministic in-episode offsets."""
    import numpy as np

    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for episode in sorted(eligible_ids):
        meta = episodes[episode]
        if meta["length"] > horizon:
            groups[meta["tasks"][0]].append(episode)
    tasks = list(rng.permutation(sorted(groups)))
    for task in tasks:
        rng.shuffle(groups[task])
    windows = []
    while len(windows) < count:
        advanced = False
        for task in tasks:
            if not groups[task] or len(windows) == count:
                continue
            episode = groups[task].pop()
            start = int(rng.integers(0, episodes[episode]["length"] - horizon))
            windows.append({"episode_index": episode, "frame_index": start, "task": str(task)})
            advanced = True
        if not advanced:
            raise ValueError(f"Need {count} unique source episodes, found {len(windows)}")
    return windows

def write_new(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")
