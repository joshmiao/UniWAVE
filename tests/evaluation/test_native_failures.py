"""Accepted policy failures must survive RPC and worker recovery unchanged."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from uniwave.evaluation.robotwin.errors import PolicyActionError
from uniwave.evaluation.robotwin.remote_policy import RemoteUniWAVERoboTwinPolicy,PolicyActionError as RemotePolicyActionError
from uniwave.evaluation.robotwin.server import DynamicBatchRPCServer,rpc_call
from uniwave.evaluation.robotwin.rollout import evaluate_accepted_episode
from uniwave.evaluation.robotwin.runner import _task,thread_environment


def test_typed_rpc_action_failure_keeps_connection_and_next_episode():
    class Predictor:
        def predict_chunks(self,observations,instructions):
            if observations[0]['bad']:raise PolicyActionError('invalid generated glyph')
            value=np.zeros((len(observations),32,16),np.float32);value[:,:,[3,11]]=1
            return value
    server=DynamicBatchRPCServer(Predictor(),port=0,authkey='test-only',max_batch_size=1,max_wait_ms=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();assert server.ready.wait(5)
    host,port=server.bound_address
    client=RemoteUniWAVERoboTwinPolicy(host=host,port=port,authkey='test-only')
    try:
        with pytest.raises(RemotePolicyActionError) as error:client.next_action({'bad':True},'same instruction')
        assert error.value.policy_failure is True
        client.reset()
        assert client.next_action({'bad':False},'same instruction').shape==(16,)
    finally:
        client.close();rpc_call(host=host,port=port,authkey='test-only',request={'op':'shutdown'},timeout_s=5);thread.join(5)


@pytest.mark.parametrize('error',[TimeoutError('transport timeout'),ValueError('malformed input'),RuntimeError('CUDA out of memory')])
def test_infrastructure_or_input_failure_is_not_policy_score(error):
    env=SimpleNamespace(take_action_cnt=0,step_lim=2,get_obs=lambda:{},eval_success=False)
    def fail(*args):raise error
    with pytest.raises(type(error),match=str(error)):
        evaluate_accepted_episode(env,object(),fail,lambda model:None)


def test_accepted_loop_scores_action_rejection_and_preserves_success():
    env=SimpleNamespace(take_action_cnt=0,step_lim=2,get_obs=lambda:{},eval_success=False)
    def reject(*args):raise RemotePolicyActionError('invalid generated quaternion')
    success,error=evaluate_accepted_episode(env,object(),reject,lambda model:None)
    assert success is False and error['type']=='PolicyActionError' and env.take_action_cnt==0
    def succeed(task,*args):task.take_action_cnt+=1;task.eval_success=True
    assert evaluate_accepted_episode(env,object(),succeed,lambda model:None)==(True,None)


@pytest.mark.parametrize('case,expected_status,attempts,rate',[
    ('policy','COMPLETE',1,0),('policy_then_cleanup_crash','COMPLETE',1,0),
    ('accepted_then_transport_crash','FAILED',1,None),('pre_acceptance_transport_crash','COMPLETE',2,1)])
def test_worker_retry_never_replaces_accepted_episode(tmp_path,case,expected_status,attempts,rate):
    root=tmp_path/'native';(root/'script').mkdir(parents=True)
    (root/'script/eval_policy.py').write_text('''import argparse,json,sys
from pathlib import Path
import yaml
p=argparse.ArgumentParser();p.add_argument('--config');c=yaml.safe_load(Path(p.parse_args().config).read_text())
d=Path(c['eval_output_dir']);case=c['test_failure_case']
if case=='pre_acceptance_transport_crash' and d.name=='attempt_1':sys.exit(1)
(d/'accepted_episodes.jsonl').write_text(json.dumps({'episode':0,'seed':800000})+'\\n')
if case=='accepted_then_transport_crash':sys.exit(1)
success=case=='pre_acceptance_transport_crash'
(d/'episodes.jsonl').write_text(json.dumps({'episode':0,'seed':800000,'success':success,'termination':'success' if success else 'policy_action_rejected'})+'\\n')
if case=='policy_then_cleanup_crash':sys.exit(1)
(d/'_result_clean.txt').write_text(str(int(success)))
''')
    result=_task(root,tmp_path/'output',Path(sys.executable),dict(port=1,authkey='test-only'),
        'original_task','demo_clean',dict(test_failure_case=case),thread_environment(1),3,20,episode_id=0)
    assert result['status']==expected_status and result['success_rate']==rate
    assert len(result['attempts'])==attempts
    if case.startswith('policy'):assert result['policy_failures']==1


@pytest.mark.parametrize('failure,policy_failure',[
    (ValueError('invalid action glyph: absent/nonfinite/degenerate markers'),True),
    (ValueError('malformed input image'),False),(RuntimeError('CUDA out of memory'),False)])
def test_prediction_boundary_does_not_misclassify_input_or_cuda(monkeypatch,failure,policy_failure):
    import torch
    from uniwave.evaluation.robotwin import online_predictor
    monkeypatch.setattr(online_predictor,'rgb_frame',lambda obs:torch.zeros(3,1,1))
    def infer(**kwargs):raise failure
    policy=SimpleNamespace(model=SimpleNamespace(memory_frames=0,infer_action=infer),num_inference_steps=10,
        decoder='cnn',inference_arguments=lambda **kwargs:{})
    predictor=online_predictor.OnlinePredictor(policy)
    with pytest.raises(Exception) as caught:
        predictor.predict_batch([{}],[np.zeros(16)],['unchanged instruction'],[torch.Generator().manual_seed(42)])
    assert (getattr(caught.value,'policy_failure',False) is True)==policy_failure


def test_batched_decoder_rejection_is_not_resampled(monkeypatch):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from uniwave.evaluation.robotwin import online_predictor
    from uniwave.evaluation.robotwin.batch_predictor import BatchPredictor
    from uniwave.evaluation.robotwin.server import DynamicBatcher
    monkeypatch.setattr(online_predictor,'rgb_frame',lambda obs:torch.zeros(3,1,1))
    calls=[]
    def infer(**kwargs):
        calls.append(len(kwargs['prompt']))
        assert len(kwargs['prompt'])==2
        value=torch.zeros(1,32,16);value[:,:,[3,11]]=1
        results=[];errors=[]
        for text in kwargs['prompt']:
            bad='bad' in text
            results.append(None if bad else {'action':value})
            errors.append(dict(phase='action_decoder',error_type='ValueError',message='invalid action glyph: absent/nonfinite/degenerate markers') if bad else None)
        return dict(results=results,errors=errors)
    policy=SimpleNamespace(model=SimpleNamespace(memory_frames=0,infer_action_batch_isolated=infer),num_inference_steps=10,
        decoder='cnn',inference_arguments=lambda **kwargs:{})
    predictor=BatchPredictor.__new__(BatchPredictor)
    predictor.predictor=online_predictor.OnlinePredictor(policy)
    predictor.boundary=SimpleNamespace(state=lambda obs:np.zeros(16))
    batcher=DynamicBatcher(predictor,max_batch_size=2,max_wait_ms=500)
    try:
        with ThreadPoolExecutor(2) as pool:
            bad=pool.submit(batcher.predict,{},'bad');good=pool.submit(batcher.predict,{},'good')
            with pytest.raises(PolicyActionError):bad.result(timeout=5)
            assert good.result(timeout=5).shape==(32,16)
        assert calls==[2]
    finally:batcher.close()
