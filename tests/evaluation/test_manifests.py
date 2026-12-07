import copy
import json
from types import SimpleNamespace
import pytest
import torch
from uniwave.evaluation.datasets.manifests import prepare_manifest
from uniwave.evaluation.datasets.evaluation_config import target_matches


def dataset(root):
    return SimpleNamespace(root=root,episode_ids=list(range(6)),
        episodes={i:{'length':50+i,'tasks':['task'+str(i%2)]} for i in range(6)},
        contract={'dataset_root':str(root),'metadata_sha256':'meta','source_parquet_sha256':{'p':'sha'},
            'source_videos':[],'horizon':32,'ratio':4,'sample_stride':1,'split':'all','tail_policy':'error'},
        numeric_window=lambda ep,start:(torch.zeros(32,16),torch.zeros(33,16)))


def test_fixed_manifest_reuse_and_source_change_fail(tmp_path):
    source=dataset(tmp_path);path=tmp_path/'fixed.json'
    first=prepare_manifest(source,path,count=4,seed=123)
    assert first==prepare_manifest(source,path,count=4,seed=123)
    assert len({w['episode_index'] for w in first['windows']})==4
    source.contract['source_parquet_sha256']['p']='changed'
    with pytest.raises(ValueError,match='source'):prepare_manifest(source,path,count=4,seed=123)


def test_manifest_cannot_hide_padding_or_duplicates(tmp_path):
    source=dataset(tmp_path);path=tmp_path/'fixed.json'
    value=prepare_manifest(source,path,count=4,seed=123)
    invalid=copy.deepcopy(value);invalid['windows'][1]=invalid['windows'][0]
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError,match='Duplicate'):prepare_manifest(source,path,count=4,seed=123)
    invalid=copy.deepcopy(value);invalid['windows'][0]['frame_index']=49
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError,match='padded'):prepare_manifest(source,path,count=4,seed=123)


def test_public_factory_identity_is_recognized_without_rewriting_metadata():
    assert target_matches('uniwave.data.robodojo.dataset.RoboDojoActionImageDataset','uniwave_v2.dataset.RoboDojoActionImageDataset')


def test_raw_robotwin_rgb_panel_does_not_require_depth(tmp_path,monkeypatch):
    from uniwave.evaluation.datasets.manifests import prepare_robotwin_manifest
    from uniwave.data.robotwin import robotwin_streams
    from uniwave.data.robotwin.robotwin_adapter import CAMERAS
    calls=[]
    def stat(path):
        calls.append(str(path))
        if 'depth_ffv1' in str(path):raise FileNotFoundError('No depth in RGB-only source')
        return {'fixture':'rgb'}
    monkeypatch.setattr(robotwin_streams,'stat_identity',stat)
    episodes={i:{'length':33} for i in range(100)}
    refs={f'videos/chunk-000/observation.images.{camera}/episode_{ep:06d}.mp4':{'fixture':'rgb'} for ep in episodes for camera in CAMERAS}
    source=SimpleNamespace(root=tmp_path,adapter_id='robotwin_lerobot_v21_raw_v1',require_depth_sources=False,
        episode_ids=list(episodes),episodes=episodes,task_episode_map={i:f'task{i//2:02d}' for i in episodes},
        cohorts={i:'clean' if i%2==0 else 'rand' for i in episodes},rgb_inventory={'source_files':refs},
        source_identity='test',contract=dict(dataset_adapter='robotwin_lerobot_v21_raw_v1',horizon=32,ratio=4,
            video_offsets=list(range(0,33,4)),sampling='complete_future_no_padding',augmentation={}),
        window_info=lambda ep,start:dict(episode_index=ep,frame_index=start,cohort='clean' if ep%2==0 else 'rand'),
        bind_manifest_sources=lambda value:None)
    manifest=prepare_robotwin_manifest(source,tmp_path/'rgb.json',count=100,seed=0)
    assert len(manifest['windows'])==100 and len(calls)==300
    assert all(len(w['video_source_refs'])==3 for w in manifest['windows'])
    source.require_depth_sources=True
    with pytest.raises(FileNotFoundError,match='No depth'):prepare_robotwin_manifest(source,tmp_path/'pm.json',count=100,seed=0)
