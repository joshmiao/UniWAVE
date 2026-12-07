"""Fixed-source semantics: condition and target tracks must never be conflated."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from uniwave.evaluation.datasets import benchmark as module
from uniwave.evaluation.datasets.benchmark_reader import Benchmark


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    (tmp_path/'index.json').write_text('{}')
    (tmp_path/'ordered_samples.json').write_text(json.dumps(dict(data_revision='test',counts={'training_full700':2,'collected680':2},
        rows=[{'subset':sub,'sample_id':sid} for sub in ('training_full700','collected680') for sid in ('a','b')])))
    states=np.zeros((33,16),np.float32);states[:,0]=np.arange(33);states[:,3]=states[:,11]=1
    commands=states[1:].copy();commands[:,0]+=100
    raw=dict(observed_states=states,requested_actions=commands,
        rgb=np.zeros((3,33,1,1,3),np.uint8),model_rgb_ticks=np.arange(0,33,4),
        action_is_pad=np.zeros(32,bool),state_is_pad=np.zeros(33,bool),rgb_is_pad=np.zeros(33,bool))
    def reader(root,subset,**kwargs):
        sample=dict(target_semantics='original_command' if subset=='training_full700' else 'achieved_eef_gripper_proxy',
            task='move',instruction='move the object',profile='larger',branch='expert_command_replay')
        samples={sid:{**sample,'source':{'episode_index':j,'frame_index':0,'manifest_index':j},'scene_index':j+20,'scene_id':str(j)} for j,sid in enumerate(('a','b'))}
        return SimpleNamespace(subset=subset,samples=samples,raw=lambda sid:raw)
    monkeypatch.setattr(module,'Benchmark',reader)
    monkeypatch.setattr(module,'make_action_codec',lambda config:object())
    def factory(subset='collected680',stage='idm',**kwargs):
        return module.FixedBenchmarkDataset(tmp_path,{'model':{'renderer_config':{}}},subset=subset,stage=stage,**kwargs)
    return factory,raw,tmp_path


def test_idm_labels_follow_source_semantics(fixed):
    factory,raw,_=fixed
    assert torch.equal(factory().numeric_window(0,0)[0],torch.tensor(raw['observed_states'][1:]))
    assert torch.equal(factory(subset='training_full700').numeric_window(0,0)[0],torch.tensor(raw['requested_actions']))


def test_acwm_requested_and_retrospective_are_explicit(fixed):
    factory,raw,_=fixed
    assert torch.equal(factory(stage='acwm').numeric_window(0,0)[0],torch.tensor(raw['requested_actions']))
    retrospective=factory(stage='acwm',action_condition='achieved')
    assert torch.equal(retrospective.numeric_window(0,0)[0],torch.tensor(raw['observed_states'][1:]))
    assert retrospective.result_source_binding([])['prospective_condition'] is False
    with pytest.raises(ValueError,match='retrospective'):factory(action_condition='achieved')
    with pytest.raises(ValueError,match='Policy'):factory(stage='policy')


def test_fixed_population_is_not_silently_truncated(fixed):
    factory,_,root=fixed
    source=factory()
    with pytest.raises(ValueError,match='count differs'):source.manifest(root/'fixed.json',count=1)
    diagnostic=factory(sample_ids=['b'])
    manifest=diagnostic.manifest(root/'fixed.json')
    assert manifest['full_population'] is False
    assert manifest['windows'][0]['generation_seed_index']==21
    with pytest.raises(ValueError,match='changed'):source.manifest(root/'fixed.json')


def test_source_padding_and_future_tick_shift_fail(fixed):
    factory,raw,_=fixed
    raw['action_is_pad'][3]=True
    with pytest.raises(ValueError,match='unpadded'):factory().numeric_window(0,0)
    with pytest.raises(ValueError,match='cannot shift'):factory().numeric_window(0,1)


def test_policy_encodes_original_instruction_and_never_reads_depth(fixed):
    factory,_,_=fixed
    source=factory(subset='training_full700',stage='policy')
    seen=[]
    source.bind_model(SimpleNamespace(encode_prompt=lambda text:(seen.extend(text) or torch.ones(1,2,3),torch.ones(1,2,dtype=torch.bool))))
    context,mask=source.context_for_window(0,0)
    assert seen==[module.PROMPT.format(task='move the object')]
    assert context.shape==(2,3) and mask.shape==(2,)
    with pytest.raises(ValueError,match='no depth'):source.source_geometry(0,0)


def test_reader_hash_and_root_confinement(tmp_path):
    rows={'complete':True,'samples':1,'rows':[{'sample_id':'a'}]}
    data=json.dumps(rows).encode();(tmp_path/'rows.json').write_bytes(data)
    ref={'path':'rows.json','bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    (tmp_path/'index.json').write_text(json.dumps({'subsets':{'training_full700':{'complete':True,'index':ref}}}))
    reader=Benchmark(tmp_path,'training_full700')
    with pytest.raises(ValueError,match='safe'):reader.path({**ref,'path':'../rows.json'})
    (tmp_path/'rows.json').write_bytes(data.replace(b'"a"',b'"b"'))
    with pytest.raises(ValueError,match='SHA256'):reader.bytes(ref)
