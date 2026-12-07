from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
import pytest
from uniwave.evaluation.robotwin.server import DynamicBatchRPCServer,rpc_call
from uniwave.evaluation.robotwin.remote_policy import RemoteUniWAVERoboTwinPolicy,eval as native_eval
from uniwave.evaluation.robotwin.runner import thread_environment


class Predictor:
    def __init__(self):self.calls=[]
    def predict_chunks(self,observations,instructions):
        self.calls.append([o['value'] for o in observations])
        result=np.zeros((len(observations),32,16),np.float32)
        for i,obs in enumerate(observations):
            result[i,:,0]=obs['value'];result[i,:,[3,11]]=1
        return result


def test_real_local_rpc_batch_order_reset_and_native_ee():
    predictor=Predictor()
    server=DynamicBatchRPCServer(predictor,port=0,authkey='test-only',max_batch_size=2,max_wait_ms=100)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    assert server.ready.wait(5)
    host,port=server.bound_address
    clients=[RemoteUniWAVERoboTwinPolicy(host=host,port=port,authkey='test-only',replan_steps=2) for _ in range(2)]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(c.next_action,{'value':i+1},'original instruction') for i,c in enumerate(clients)]
            assert [f.result()[0] for f in futures]==[1,2]
        assert [len(v) for v in predictor.calls]==[2]
        assert not clients[0].should_request_observation()
        assert clients[0].next_action(None,'same instruction')[0]==1
        clients[0].reset();assert clients[0].should_request_observation()
        class Env:
            def get_instruction(self):return 'unchanged task goal'
            def take_action(self,action,action_type):self.record=(action,action_type)
        env=Env();native_eval(env,clients[0],{'value':9})
        assert env.record[1]=='ee' and env.record[0].shape==(16,) and env.record[0][0]==9
    finally:
        for client in clients:client.close()
        rpc_call(host=host,port=port,authkey='test-only',request={'op':'shutdown'},timeout_s=5)
        thread.join(5)
    assert not thread.is_alive()


def test_explicit_thread_caps():
    env=thread_environment(1)
    assert env['OPENBLAS_NUM_THREADS']==env['OMP_NUM_THREADS']==env['MKL_NUM_THREADS']=='1'
    with pytest.raises(ValueError):thread_environment(0)
