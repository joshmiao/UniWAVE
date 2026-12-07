import math
import numpy as np
import pytest
import torch
from uniwave.evaluation.metrics.stage_evaluation import summarize_eef,aggregate_idm,encode_stage_conditions,eef_errors
from uniwave.evaluation.metrics.fvd_metrics import frechet_distance
from uniwave.evaluation.metrics.stage_metrics import split_camera_views


def poses(windows=1):
    value=torch.zeros(windows,32,16)
    value[...,[3,11]]=1
    return value


def test_all_command_postprocessing_and_raw_audit():
    truth=poses();pred=truth.clone()
    pred[0,0,0]=0.1
    pred[...,3]=2
    pred[...,7]=1.2
    validity=torch.ones(1,32,2,dtype=torch.bool);validity[0,0]=False
    raw=pred.clone()
    report=summarize_eef(pred,truth,validity)
    assert torch.equal(pred,raw)
    assert report['num_commands']==32 and report['num_arm_poses']==64
    assert report['metrics']['translation_mm']['mean']==pytest.approx(100/64)
    assert report['metrics']['gripper_abs']['mean']==pytest.approx(0.5)
    assert report['raw_per_command_per_arm_errors']['gripper_abs'][0,0]==pytest.approx(1.2)
    assert report['diagnostics']['invalid_arm_count']==2
    expected=pred.float().reshape(1,32,2,8).clone()
    expected[...,3:7]/=expected[...,3:7].norm(dim=-1,keepdim=True)
    expected[...,7]=expected[...,7].clamp(0,1)
    errors=eef_errors(expected.reshape(1,32,16),truth)
    for metric in ('translation_mm','rotation_deg','gripper_abs'):
        assert report['metrics'][metric]['mean']==float(errors[metric].flatten().mean())
        assert report['metrics'][metric]['p95']==float(errors[metric].flatten().quantile(.95,interpolation='linear'))


def test_quantile_pools_all_arms_not_window_quantiles():
    truth=poses(2);pred=truth.clone()
    pred[0,:,0]=torch.arange(32)/1000
    pred[1,:,8]=1
    valid=torch.zeros(2,32,2,dtype=torch.bool)
    report=aggregate_idm({'cnn':pred},truth,{'cnn':valid},[1,2],decoders=('cnn',))['cnn']
    expected=eef_errors(pred,truth)['translation_mm'].flatten()
    assert report['metrics']['translation_mm']['p95']==float(expected.quantile(.95))
    assert report['num_arm_poses']==128
    assert report['diagnostics']['invalid_arm_count']==128


@pytest.mark.parametrize('kind',['nan','zero','overflow'])
def test_undefined_predictions_fail_the_population(kind):
    truth=poses();pred=truth.clone()
    if kind=='nan':pred[0,4,0]=float('nan')
    elif kind=='zero':pred[0,4,3:7]=0
    else:pred[0,4,3:7]=3e38
    with pytest.raises(ValueError):summarize_eef(pred,truth)


def test_shortest_rotation_and_units():
    truth=poses();pred=truth.clone()
    pred[...,3]=-1
    pred[...,0]=.001
    values=eef_errors(pred,truth)
    assert values['rotation_deg'].max()==0
    assert torch.allclose(values['translation_mm'][:, :, 0],torch.ones(1,32))


@pytest.mark.parametrize('stage,expected',[('joint',[1,1]),('acwm',[1,9]),('idm',[9,1])])
def test_encoding_cannot_see_forbidden_future_stream(stage,expected):
    class Encoder:
        def __init__(self):self.seen=[]
        def _encode(self,value):
            self.seen.append(value.clone())
            frames=1 if value.shape[2]==1 else 3
            return torch.zeros(1,48,frames,2,2)
    model=Encoder();rgb=torch.zeros(1,3,9,8,8);action=rgb.clone()
    rgb[:,:,1:]=77;action[:,:,1:]=99
    encode_stage_conditions(model,stage,rgb,action)
    assert [value.shape[2] for value in model.seen]==expected
    for value,frames in zip(model.seen,expected):
        if frames==1:assert value.max()==0


def test_rgb_camera_order_and_no_resize():
    video=torch.zeros(8,3,384,320);video[:,:,:256]=1;video[:,:,256:,:160]=2;video[:,:,256:,160:]=3
    views=split_camera_views(video)
    assert views['head'].shape==(8,3,256,320)
    assert views['left_wrist'].mean()==2 and views['right_wrist'].mean()==3


def test_fvd_psd_formula():
    values=np.random.default_rng(2).normal(size=(10,6)).astype(np.float32)
    assert frechet_distance(values,values)==pytest.approx(0,abs=1e-10)
    assert frechet_distance(values,values+2)==pytest.approx(24,rel=1e-6)
