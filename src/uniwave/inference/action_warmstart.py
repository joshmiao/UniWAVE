"""Action image alignment and transactional history for opt-in RoboTwin RPC."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import pickle
import threading


def aligned_action_video(initial_image, previous_tail, codec):
    """Build current anchor, old actions25..32 and final action held24 steps.

    Input/output pixels remain floating [-1,1]. The hold frame retains the old
    final frame's padding columns, which join_patches otherwise fills with0.
    """
    import torch
    if codec.pack_size != 4 or (codec.height, codec.width) != (384, 320):
        raise ValueError('Warmstart requires the own v1 pack4 384x320 codec')
    if initial_image.ndim != 4 or tuple(initial_image.shape[1:]) != (3,384,320):
        raise ValueError('Initial action image must be Bx3x384x320')
    if previous_tail is None:
        return initial_image.unsqueeze(2).expand(-1,-1,9,-1,-1).contiguous()
    if tuple(previous_tail.shape) != (len(initial_image),3,2,384,320):
        raise ValueError('Previous tail must contain raw frames7/8, Bx3x2x384x320')
    tail = previous_tail.to(initial_image)
    patches = codec.split_patches(tail[:,:,1])
    hold = codec.join_patches(patches[:,3:4].expand(-1,4,-1,-1,-1,-1,-1))
    used_width = codec.tile_width * 3
    hold[...,used_width:] = tail[:,:,1,...,used_width:]
    return torch.cat((initial_image.unsqueeze(2),tail,
                      hold.unsqueeze(2).expand(-1,-1,6,-1,-1)),dim=2)


@dataclass
class _History:
    query: int
    tick: int
    fingerprint: bytes
    action: object
    tail: object


class ActionHistory:
    """One response/tail per active session; all operations share one lock.

    A batch is validated in full before publishing any state. Failed batches
    can therefore be split into singleton retries without advancing twice.
    """
    def __init__(self):
        self.sessions = {}
        self.lock = threading.RLock()

    def reset(self, session):
        with self.lock:
            self.sessions.pop(session,None)

    @staticmethod
    def _key(request):
        required=('session_id','query_index','previous_query','executed_commands','command_tick')
        if not isinstance(request,dict) or any(k not in request for k in required):
            raise ValueError('Warmstart predict requires session/query/execution acknowledgement')
        if not isinstance(request['session_id'],str) or not request['session_id']:
            raise ValueError('A nonempty session_id is required')
        for key in required[1:]:
            if type(request[key]) is not int:
                raise ValueError(key+' must be an integer')
        return request['session_id']

    def run(self, observations, instructions, requests, infer):
        with self.lock:
            keys = [self._key(r) for r in requests]
            if len(set(keys)) != len(keys):
                raise ValueError('A batch cannot contain two requests for the same session')
            fingerprints = [hashlib.sha256(pickle.dumps((o,i,r),protocol=5)).digest()
                            for o,i,r in zip(observations,instructions,requests)]
            histories = [self.sessions.get(k) for k in keys]
            cached, fresh = {}, []
            for index,(r,h,fp) in enumerate(zip(requests,histories,fingerprints)):
                q,tick = r['query_index'],r['command_tick']
                if h is not None and q == h.query:
                    if fp != h.fingerprint:
                        raise ValueError('Repeated query changed input or acknowledgement')
                    cached[index] = h.action.copy()
                    continue
                if h is None:
                    if (q,r['previous_query'],r['executed_commands'],tick) != (0,-1,0,0):
                        raise ValueError('New session requires query0 and zero executed commands')
                elif (q,r['previous_query'],r['executed_commands'],tick) != (h.query+1,h.query,24,h.tick+24):
                    raise ValueError('Next query requires continuous query and exactly24 executed commands')
                fresh.append(index)
            proposals=[]
            if fresh:
                actions,tails = infer([observations[i] for i in fresh],
                    [instructions[i] for i in fresh], [None if histories[i] is None else histories[i].tail for i in fresh])
                import numpy as np
                if len(actions)!=len(fresh) or len(tails)!=len(fresh):
                    raise ValueError('Inference batch response cardinality changed')
                for position,index in enumerate(fresh):
                    action = np.asarray(actions[position],dtype=np.float32)
                    tail = tails[position]
                    if action.shape != (32,16) or not np.isfinite(action).all():
                        raise ValueError('Warmstart requires finite32x16 commands')
                    if tuple(tail.shape)!=(1,3,2,384,320) or not bool(tail.isfinite().all()):
                        raise ValueError('Warmstart requires finite two-frame Action Image history')
                    proposals.append((index,_History(requests[index]['query_index'],requests[index]['command_tick'],
                        fingerprints[index],action.copy(),tail.detach().cpu().clone())))
            for index,h in proposals:
                self.sessions[keys[index]]=h
                cached[index]=h.action.copy()
            return [cached[i] for i in range(len(requests))]
