"""Native RoboTwin EE16 client. Transport is authenticated and localhost-only."""
from collections import deque
from multiprocessing.connection import Client
import numpy as np


class PolicyActionError(ValueError):
    """An evaluated model produced unusable actions; this accepted episode fails."""
    policy_failure = True


class RemoteUniWAVERoboTwinPolicy:
    def __init__(self,*,host,port,authkey,request_timeout_s=600,replan_steps=24):
        if host not in ('127.0.0.1','localhost') or not authkey:
            raise ValueError('Authenticated localhost endpoint required')
        if not 1<=int(replan_steps)<=32 or not 0<int(port)<65536 or request_timeout_s<=0:
            raise ValueError('Invalid replan prefix, port or request timeout')
        self.pending_actions=deque();self.replan_steps=int(replan_steps)
        self.request_timeout_s=float(request_timeout_s)
        self._connection=Client((host,int(port)),authkey=authkey.encode())
        if self._request({'op':'ping'}).get('status')!='ready':
            self.close();raise RuntimeError('Model server not ready')

    def _request(self,value):
        if self._connection is None:raise RuntimeError('Model connection is closed')
        try:
            self._connection.send(value)
            if not self._connection.poll(self.request_timeout_s):raise TimeoutError('UniWAVE model request timed out')
            result=self._connection.recv()
            if not isinstance(result,dict) or result.get('ok') is not True:
                if isinstance(result,dict) and result.get('error_kind')=='policy_action':
                    raise PolicyActionError(f"{result.get('error_type')}: {result.get('error')}")
                raise RuntimeError(f'Model server failed: {result}')
            return result['result']
        except PolicyActionError:
            raise
        except Exception:
            self.close();raise

    def close(self):
        connection,self._connection=self._connection,None
        if connection is not None:connection.close()

    def reset(self):self.pending_actions.clear()

    def should_request_observation(self):return not self.pending_actions

    def next_action(self,observation,instruction):
        if not self.pending_actions:
            if observation is None:raise ValueError('Observation required at replan')
            chunk=np.asarray(self._request({'op':'predict','observation':observation,'instruction':str(instruction)}),dtype=np.float32)
            if chunk.shape!=(32,16) or not np.isfinite(chunk).all():raise PolicyActionError('Expected finite32x16 EEF commands')
            arms=chunk.reshape(32,2,8)
            if not np.allclose(np.linalg.norm(arms[...,3:7],axis=-1),1,atol=1e-4,rtol=0) or np.any((arms[...,7]<0)|(arms[...,7]>1)):
                raise PolicyActionError('Expected unit wxyz and gripper ratio0..1')
            self.pending_actions.extend(row.copy() for row in chunk[:self.replan_steps])
        return self.pending_actions.popleft()


def get_model(args):
    return RemoteUniWAVERoboTwinPolicy(host=args.get('policy_server_host','127.0.0.1'),port=args['policy_server_port'],
        authkey=args['policy_server_authkey'],request_timeout_s=args.get('request_timeout_s',600),replan_steps=args.get('replan_steps',24))


def reset_model(model):model.reset()


def eval(task_env,model,observation):
    task_env.take_action(model.next_action(observation,task_env.get_instruction()),action_type='ee')
