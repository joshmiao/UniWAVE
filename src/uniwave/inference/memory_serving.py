"""Private policy-owned history and complete GPU requests. No model KV cache."""
from __future__ import annotations
import copy
import hashlib
import threading
import uuid
from collections import OrderedDict
import numpy as np

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def cameras(observation):
    arrays = [np.asarray(observation['vision'][name]['color']) for name in CAMERAS]
    if any(a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3 for a in arrays):
        raise ValueError('Memory cameras require native uint8 HWC RGB')
    if len({a.shape for a in arrays}) != 1:
        raise ValueError('Camera shapes disagree')
    return np.stack(arrays).copy()


def snapshot(value):
    """Copy RGB, state, instruction, memory and caller noise identity together."""
    return copy.deepcopy(value)


def digest(value):
    # Digest is used only for same-tick duplicate checks, never as a cache key.
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, dict):
        return tuple((k, digest(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(digest(v) for v in value)
    return value


def observation_guard_diagnostic(row, state, expected_episode):
    """Failure-only bounded metadata; never serialize observations or pixels."""
    def kind(value):
        result = dict(type=type(value).__name__)
        if isinstance(value, (np.ndarray, np.generic)):
            result.update(dtype=str(value.dtype), shape=list(value.shape))
        if isinstance(value, (np.number, float, complex)):
            result['nonfinite'] = not bool(np.isfinite(value))
        return result
    def different(left, right, path='observation', depth=0):
        if depth > 32:return dict(path=path[:256], reason='depth_limit')
        if type(left) is not type(right):
            return dict(path=path[:256], reason='type', row=kind(left), stored=kind(right))
        if isinstance(left, dict):
            if left.keys() != right.keys():return dict(path=path[:256], reason='keys')
            for key in sorted(left):
                found = different(left[key], right[key], path+'.'+str(key), depth+1)
                if found is not None:return found
            return None
        if isinstance(left, (list, tuple)):
            if len(left) != len(right):return dict(path=path[:256], reason='length')
            for index, (a, b) in enumerate(zip(left, right)):
                found = different(a, b, path+'['+str(index)+']', depth+1)
                if found is not None:return found
            return None
        if digest(left) != digest(right):
            return dict(path=path[:256], reason='content', row=kind(left), stored=kind(right))
        return None
    result = dict(env_idx=int(row.get('env_idx', 0)), state_present=state is not None,
        tick_present=state is not None and state['tick'] is not None,
        episode_matches=state is not None and state['episode_id'] == expected_episode,
        tick=None if state is None else state['tick'],
        expected_episode=None if expected_episode is None else str(expected_episode)[:128],
        stored_episode=None if state is None else str(state['episode_id'])[:128],
        row_digest=hashlib.sha256(repr(digest(row)).encode()).hexdigest())
    if state is not None:
        result['stored_digest'] = hashlib.sha256(repr(digest(state['observation'])).encode()).hexdigest()
        result['observation_matches'] = bool(digest(row) == digest(state['observation']))
        result['first_difference'] = different(row, state['observation'])
    return result


class PolicyAdapter:
    """Policy SDK: one independently resettable history per real environment.

    A transport receives a complete immutable snapshot. Noise identity/state is
    supplied by the existing noise protocol; this class never samples/reseeds it.
    """
    def __init__(self, model_identity, *, memory=True, offset=32):
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 1:
            raise ValueError('offset must be a positive checkpoint-bound integer')
        self.model_identity = str(model_identity)
        self.memory, self.offset = bool(memory), offset
        self._envs = {}
        self._lock = threading.RLock()

    def reset(self, env_id=None, *, episode_id=None):
        with self._lock:
            if env_id is None:
                self._envs.clear()
                return None
            identity = str(episode_id or uuid.uuid4().hex)
            old = self._envs.get(env_id)
            if old and old['episode_id'] == identity:
                raise ValueError('Reset requires a fresh episode identity')
            self._envs[env_id] = dict(episode_id=identity, frames=OrderedDict(),
                                     anchor=None, tick=None, observation=None,
                                     pending=None, gaps=[], completed=set())
            return identity

    def switch_model(self, model_identity):
        with self._lock:
            self.model_identity = str(model_identity)
            for state in self._envs.values():
                state['pending'] = None
            # Raw observed history remains physical truth; no latent cache exists.

    def observe(self, observation, *, env_id, episode_id, tick):
        if not self.memory:
            return  # Nonmemory policy keeps its existing observation ABI.
        if not isinstance(tick, int) or isinstance(tick, bool) or tick < 0:
            raise ValueError('tick must be a real nonnegative control counter')
        with self._lock:
            state = self._envs.get(env_id)
            if state is None or state['episode_id'] != str(episode_id):
                raise ValueError('Observation belongs to an unreset/stale episode')
            raw, obs = cameras(observation), snapshot(observation)
            last = state['tick']
            if last is not None and tick < last:
                raise ValueError('Control tick moved backwards')
            if last == tick:
                if digest(obs) != digest(state['observation']):
                    raise ValueError('Conflicting observations at one control tick')
                return
            if last is None and tick != 0:
                raise ValueError('Episode anchor tick0 is missing')
            if last is not None and tick > last + 1:
                state['gaps'].append((last + 1, tick - 1))
            if tick == 0:
                state['anchor'] = raw.copy()
            state['frames'][tick] = raw
            while len(state['frames']) > self.offset + 1:
                state['frames'].popitem(last=False)
            # Also age by actual ticks when observations skip ticks.
            for old in list(state['frames']):
                if old < tick - self.offset:
                    del state['frames'][old]
            state.update(tick=tick, observation=obs, pending=None)

    def get_action(self, *, env_id, episode_id, request_id, noise_protocol, mode='policy'):
        """Build a complete request; transport inference is a separate operation."""
        if mode not in ('policy', 'acwm', 'idm'):
            raise ValueError('Unknown inference mode')
        if not self.memory:
            raise ValueError('Use the legacy nonmemory get_action path')
        if not request_id or noise_protocol is None:
            raise ValueError('Explicit request/noise protocol identity required')
        with self._lock:
            state = self._envs.get(env_id)
            if not state or state['episode_id'] != str(episode_id) or state['tick'] is None:
                raise ValueError('No current observation for this episode')
            if str(request_id) in state['completed']:
                raise ValueError('Completed request cannot be issued again')
            pending = state['pending']
            if pending is not None:
                if pending['request_id'] != str(request_id):
                    raise ValueError('An action request is already pending')
                if digest(pending['noise_protocol']) != digest(noise_protocol) or pending['mode'] != mode:
                    raise ValueError('Retry changed request/noise identity')
                return snapshot(pending)
            tick = state['tick']; recent = max(0, tick - self.offset)
            if tick >= self.offset and recent not in state['frames']:
                raise ValueError(f'Exact recent control tick {recent} is missing')
            recent_raw = state['anchor'] if tick < self.offset else state['frames'][recent]
            request = dict(schema='uniwave-policy-memory-request-v1', env_id=env_id,
                episode_id=str(episode_id), query_tick=tick, observation_control_tick=tick, request_id=str(request_id),
                model_identity=self.model_identity, mode=mode, noise_protocol=snapshot(noise_protocol),
                observation=snapshot(state['observation']),
                memory=dict(offset=self.offset, frames=np.stack([state['anchor'], recent_raw]),
                            valid=[True, tick >= self.offset], source_ticks=[0, recent]))
            state['pending'] = snapshot(request)
            return snapshot(request)

    def accept_reply(self, reply):
        with self._lock:
            state = self._envs.get(reply.get('env_id'))
            pending = state and state['pending']
            keys = ('env_id', 'episode_id', 'query_tick', 'request_id', 'model_identity')
            if not pending or any(reply.get(k) != pending[k] for k in keys):
                raise ValueError('Stale, reordered or duplicate response identity')
            if state['tick'] != pending['query_tick'] or self.model_identity != pending['model_identity']:
                raise ValueError('Policy advanced before response')
            state['completed'].add(pending['request_id'])
            state['pending'] = None
            return snapshot(reply['result'])


def validate_request(request, *, model_identity, offset=32):
    keys = ('schema','env_id','episode_id','query_tick','observation_control_tick','request_id','model_identity','mode','noise_protocol','observation','memory')
    if any(k not in request for k in keys):
        raise ValueError('Incomplete memory request')
    if request['schema'] != 'uniwave-policy-memory-request-v1' or request['model_identity'] != model_identity:
        raise ValueError('Memory schema/model identity mismatch')
    tick = request['query_tick']
    if not isinstance(tick, int) or isinstance(tick, bool) or tick < 0:
        raise ValueError('Invalid control tick')
    if request['observation_control_tick'] != tick:
        raise ValueError('Current condition tick differs from query tick')
    m = request['memory']; frames = np.asarray(m['frames'])
    if not isinstance(m['valid'],list) or len(m['valid']) != 2 or any(type(v) is not bool for v in m['valid']):
        raise ValueError('Memory validity must contain two explicit booleans')
    if not isinstance(m['source_ticks'],list) or len(m['source_ticks']) != 2 or any(type(v) is not int for v in m['source_ticks']):
        raise ValueError('Memory source ticks must contain two exact integers')
    current = cameras(request['observation'])
    if m['offset'] != offset or m['valid'] != [True, tick >= offset] or m['source_ticks'] != [0, max(0,tick-offset)]:
        raise ValueError('Memory provenance/valid contract mismatch')
    if frames.dtype != np.uint8 or frames.shape != (2, *current.shape):
        raise ValueError('Memory shape/dtype differs from native current cameras')
    if tick <= offset and not np.array_equal(frames[0], frames[1]):
        raise ValueError('Two roles with source tick0 must share actual anchor pixels')
    if tick == 0 and not np.array_equal(frames[0], current):
        raise ValueError('Tick0 current condition differs from anchor')
    if request['mode'] not in ('policy','acwm','idm') or request['noise_protocol'] is None:
        raise ValueError('Missing mode/noise protocol')
    return request


def memory_model_inputs(requests, model, *, model_identity, offset=32):
    """Sole memory VAE encoding bridge. Model receives only encoded memories."""
    import torch
    from uniwave.data.robodojo.dataset import compose_rgb_frames
    for request in requests:
        validate_request(request, model_identity=model_identity, offset=offset)
    latent_roles = []
    for role in range(2):
        raw = []
        for request in requests:
            # Same canonical preprocessing as training; each role T=1 separately.
            view = torch.from_numpy(request['memory']['frames'][role].copy()).permute(0,3,1,2).unsqueeze(1)
            raw.append(compose_rgb_frames(view))
        encoded = model._encode(torch.stack(raw))
        if encoded.ndim != 5 or encoded.shape[2] != 1 or not bool(torch.isfinite(encoded).all()):
            raise ValueError('Independent memory single-frame encode must return one latent')
        latent_roles.append(encoded)
    return dict(memory_video_latents=torch.cat(latent_roles, dim=2),
                memory_valid=torch.tensor([r['memory']['valid'] for r in requests],dtype=torch.bool),
                memory_source_ticks=torch.tensor([r['memory']['source_ticks'] for r in requests],dtype=torch.int64),
                window_control_tick=torch.tensor([r['query_tick'] for r in requests],dtype=torch.int64))


def filter_requests(requests, *, model_identity, offset=32):
    """One row selection for observation/prompt/state/memory/noise/identity."""
    accepted, positions, errors = [], [], {}
    for index, request in enumerate(requests):
        try:
            validate_request(request, model_identity=model_identity, offset=offset)
            accepted.append(snapshot(request)); positions.append(index)
        except (KeyError, TypeError, ValueError) as error:
            errors[index] = str(error)
    return accepted, positions, errors


class PolicySDK:
    """Policy-side RPC facade; runner only emits generic observe/reset calls."""
    def __init__(self, transport, adapter, noise_identity):
        self.transport, self.adapter = transport, adapter
        self.noise_identity = noise_identity
        self.episodes, self.counter = {}, 0

    def observe(self, observation, *, env_id, tick):
        if not self.adapter.memory:
            return
        if env_id not in self.episodes:
            self.episodes[env_id] = self.adapter.reset(env_id)
        self.adapter.observe(observation, env_id=env_id,
                             episode_id=self.episodes[env_id], tick=tick)

    def reset(self, env_id=None):
        noise_reset=getattr(self.noise_identity,'reset',None)
        if callable(noise_reset):noise_reset(env_id)
        if env_id is None:
            self.episodes.clear(); self.adapter.reset()
        else:
            self.episodes[env_id] = self.adapter.reset(env_id)

    def call(self, *args, **kwargs):
        function = kwargs.get('func_name', args[0] if args else None)
        if function == 'reset':
            self.reset()
        if self.adapter.memory and function in ('update_obs', 'update_obs_batch'):
            observation = kwargs.get('obs', args[1] if len(args) > 1 else None)
            rows = [observation] if function == 'update_obs' else observation
            if not isinstance(rows, (list, tuple)) or not rows:
                raise ValueError('Observation update requires a nonempty observed batch')
            with self.adapter._lock:
                indices = [int(row.get('env_idx', 0)) for row in rows]
                if len(indices) != len(set(indices)):
                    raise ValueError('Observation updates require distinct environments')
                for index, row in zip(indices, rows):
                    state = self.adapter._envs.get(index)
                    if (state is None or state['tick'] is None or
                            state['episode_id'] != self.episodes.get(index) or
                            digest(row) != digest(state['observation'])):
                        error = ValueError('Observation update differs from the current observe record')
                        try:
                            error.observation_guard_diagnostic = observation_guard_diagnostic(
                                row, state, self.episodes.get(index))
                        except Exception as diagnostic_error:
                            error.observation_guard_diagnostic = dict(env_idx=index,
                                degraded=True, error_type=type(diagnostic_error).__name__[:128])
                        raise error
            return None
        if not self.adapter.memory or function not in ('get_action', 'get_action_batch'):
            return self.transport.call(*args, **kwargs)
        ids = [0] if function == 'get_action' else list(kwargs['obs'])
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate environment in one query')
        requests = []
        for env_id in ids:
            state = self.adapter._envs[env_id]
            if state['pending'] is not None:
                requests.append(snapshot(state['pending']))
            else:
                self.counter += 1
                requests.append(self.adapter.get_action(env_id=env_id,
                    episode_id=self.episodes[env_id], request_id=str(self.counter),
                    noise_protocol=self.noise_identity(env_id)))
        replies = self.transport.call(func_name='get_action_memory_batch', requests=requests)
        if len(replies) != len(requests):
            raise ValueError('Memory reply cardinality mismatch')
        # Identity lookup tolerates worker response reorder; no positional env state.
        by_id = {r['request_id']: r for r in replies}
        if len(by_id) != len(replies) or set(by_id) != {r['request_id'] for r in requests}:
            raise ValueError('Duplicate or foreign memory reply')
        for request in requests:
            reply = by_id[request['request_id']]
            if 'result' not in reply or any(reply.get(k) != request[k] for k in ('env_id','episode_id','query_tick','request_id','model_identity')):
                raise ValueError('Reply metadata differs from its complete request')
        outputs = [self.adapter.accept_reply(by_id[r['request_id']]) for r in requests]
        commit=getattr(self.noise_identity,'commit',None)
        if callable(commit):
            for r in requests:commit(r['env_id'],by_id[r['request_id']])
        errors = [by_id[r['request_id']].get('error') for r in requests]
        if any(error is not None for error in errors):
            if function == 'get_action':
                raise ValueError(f'Policy request rejected: {errors[0]}')
            return dict(actions=outputs, errors=errors)
        return outputs[0] if function == 'get_action' else outputs


class CompleteMemoryWorker:
    """GPU policy subsystem accepting complete requests after restart.

    infer_rows retains the selected existing noise protocol and main conditions.
    All row-aligned values are carried inside the same request object.
    """
    def __init__(self, model, model_identity, infer_rows, *, offset=32):
        self.model, self.model_identity = model, str(model_identity)
        self.infer_rows, self.offset = infer_rows, offset

    def get_action_memory_batch(self, requests):
        good, positions, errors = filter_requests(requests, model_identity=self.model_identity,
                                                   offset=self.offset)
        if errors:
            # Reject before any encode/noise draw; isolated protocol can explicitly
            # consume filter_requests errors without inventing placeholder actions.
            raise ValueError(f'Invalid memory rows: {errors}')
        inputs = memory_model_inputs(good, self.model, model_identity=self.model_identity,
                                     offset=self.offset)
        results = self.infer_rows(good, inputs)
        if len(results) != len(good):
            raise ValueError('Inference output cardinality differs from validated rows')
        keys = ('env_id','episode_id','query_tick','request_id','model_identity')
        return [dict({k: request[k] for k in keys}, result=None, error=result['_isolated_error'])
                if isinstance(result,dict) and '_isolated_error' in result else
                dict({k: request[k] for k in keys}, result=result)
                for request,result in zip(good,results)]


class CampaignServingPolicy:
    """Actual Policy inference bridge using the installed policy preprocessing ABI.

    noise_arguments returns the existing protocol's request-bound seed/generators;
    it must restore a request's pre-state on retry. No new RNG protocol is chosen.
    """
    def __init__(self, policy, model_identity, noise_arguments):
        self.policy, self.model_identity = policy, model_identity
        self.noise_arguments = noise_arguments
        self.worker = CompleteMemoryWorker(policy.model, model_identity, self._infer_rows)

    def _infer_rows(self, requests, memory_inputs):
        import torch
        from uniwave.data.robodojo.dataset import PROMPT as DEFAULT_PROMPT
        from uniwave.data.robodojo.dataset import compose_rgb_frames
        from uniwave.inference.deploy import pack_observation_state, observation_instruction, validate_eef, unpack_eef_actions
        if any(r['mode'] != 'policy' for r in requests):
            raise ValueError('Policy RPC requires policy mode; ACWM/IDM use explicit infer_latents conditions')
        images, states, prompts = [], [], []
        for request in requests:
            observation = request['observation']
            view = torch.from_numpy(cameras(observation)).permute(0,3,1,2).unsqueeze(1)
            images.append(compose_rgb_frames(view)[:,0])
            states.append(pack_observation_state(observation))
            prompts.append(DEFAULT_PROMPT.format(task=observation_instruction(observation,self.policy.default_instruction)))
        noise = self.noise_arguments(requests)
        if set(noise) - {'seed','noise_generators','rand_device'}:
            raise ValueError('Noise callback must preserve the existing model noise ABI')
        mode_arguments = self.policy.inference_arguments() if hasattr(self.policy, 'inference_arguments') else {}
        if 'noise_generators' in noise and hasattr(self.policy.model,'infer_action_batch_isolated'):
            if noise.get('seed') is not None or noise.get('rand_device','cpu') != 'cpu':
                raise ValueError('Existing isolated inference requires CPU persistent generators, no seed')
            with torch.inference_mode():
                isolated = self.policy.model.infer_action_batch_isolated(input_image=torch.stack(images),
                    proprio=torch.from_numpy(np.stack(states)),prompt=prompts,
                    action_horizon=self.policy.action_horizon,num_video_frames=self.policy.num_video_frames,
                    num_inference_steps=self.policy.num_inference_steps,decoder=self.policy.decoder,
                    noise_generators=noise['noise_generators'], **mode_arguments, **memory_inputs)
            results=[]
            for item,error in zip(isolated['results'],isolated['errors']):
                if error is not None:
                    results.append({'_isolated_error':error});continue
                action=item['action'].detach().float().cpu().numpy()[0]
                results.append(unpack_eef_actions(action[:self.policy.replan_steps]))
            return results
        with torch.inference_mode():
            output = self.policy.model.infer_action(input_image=torch.stack(images),
                proprio=torch.from_numpy(np.stack(states)), prompt=prompts,
                action_horizon=self.policy.action_horizon, num_video_frames=self.policy.num_video_frames,
                num_inference_steps=self.policy.num_inference_steps, decoder=self.policy.decoder,
                return_video=False, **mode_arguments, **memory_inputs, **noise)
        actions = output['action']
        if isinstance(actions,torch.Tensor):actions=actions.detach().float().cpu().numpy()
        actions = validate_eef(actions)
        if actions.shape != (len(requests),self.policy.action_horizon,16):
            raise ValueError('Policy action output geometry mismatch')
        return [unpack_eef_actions(chunk[:self.policy.replan_steps]) for chunk in actions]

    def get_action_memory_batch(self, requests):
        good, positions, errors = filter_requests(requests, model_identity=self.model_identity)
        from uniwave.inference.deploy import pack_observation_state, observation_instruction
        accepted, accepted_positions = [], []
        for request,index in zip(good,positions):
            try:
                pack_observation_state(request['observation'])
                observation_instruction(request['observation'],self.policy.default_instruction)
                accepted.append(request);accepted_positions.append(index)
            except (KeyError,TypeError,ValueError) as error:
                errors[index]=str(error)
        good,positions=accepted,accepted_positions
        results = self.worker.get_action_memory_batch(good) if good else []
        keys = ('env_id','episode_id','query_tick','request_id','model_identity')
        replies = [dict({k:r.get(k) for k in keys},result=None,
                    error=dict(error_type='ValueError',phase='memory_provenance',message=errors[i])) if i in errors else None
                   for i,r in enumerate(requests)]
        for index,reply in zip(positions,results):replies[index]=reply
        return replies

    def infer_mode_latents(self, requests, **main_conditions):
        """ACWM/IDM diagnostics retain explicit main conditions from caller."""
        modes = {r['mode'] for r in requests}
        if len(modes) != 1:
            raise ValueError('One shared mode per inference call required')
        mode = modes.pop()
        if main_conditions.get('stage') not in (None, {'policy':'joint','acwm':'acwm','idm':'idm'}[mode]):
            raise ValueError('Explicit main-condition stage differs from request mode')
        arguments = dict(main_conditions, stage={'policy':'joint','acwm':'acwm','idm':'idm'}[mode])
        arguments.update(memory_model_inputs(requests,self.policy.model,model_identity=self.model_identity))
        return self.policy.model.infer_latents(**arguments)


class PolicyNoiseProtocol:
    """Request-bound state for the two existing EpisodeNoiseStreams protocols."""
    def __init__(self, seed, mode):
        if mode not in ('episode_seeded_stream','per_query_seeded_singleton') or type(seed) is not int:
            raise ValueError('Explicit existing noise mode and integer seed required')
        self.seed,self.mode,self.states=seed,mode,{}

    def reset(self,env_id=None):
        if env_id is None:self.states.clear()
        else:self.states.pop(env_id,None)

    def __call__(self,env_id):
        import torch
        g=torch.Generator(device='cpu').manual_seed(self.seed)
        state=self.states.get(env_id,g.get_state().numpy()) if self.mode=='episode_seeded_stream' else g.get_state().numpy()
        return dict(mode=self.mode,seed=self.seed,pre_state=np.array(state,copy=True))

    def commit(self,env_id,reply):
        if self.mode=='episode_seeded_stream' and reply.get('noise_state_after') is not None:
            self.states[env_id]=np.array(reply['noise_state_after'],copy=True)


class RequestNoise:
    """Worker reconstructs singleton generators from complete request state."""
    def __init__(self):self.generators={}
    def __call__(self,requests):
        import torch
        generators=[];self.generators={}
        for request in requests:
            noise=request['noise_protocol']
            if noise.get('mode') not in ('episode_seeded_stream','per_query_seeded_singleton'):
                raise ValueError('Unknown original noise protocol')
            g=torch.Generator(device='cpu')
            state=np.asarray(noise['pre_state'])
            if state.dtype!=np.uint8 or state.ndim!=1:raise ValueError('Invalid request pre-RNG state')
            g.set_state(torch.from_numpy(state.copy()))
            self.generators[request['request_id']]=g;generators.append(g)
        return dict(noise_generators=generators,rand_device='cpu')
    def attach(self,replies):
        for reply in replies:
            g=self.generators.get(reply['request_id'])
            if g is not None:reply['noise_state_after']=g.get_state().numpy().copy()
        return replies


class NativeMemoryRPCTransport:
    """Use the existing WebSocket update_obs/get_action ABI, no new RPC type."""
    def __init__(self,client):self.client=client
    def call(self,*args,**kwargs):
        if kwargs.get('func_name')!='get_action_memory_batch':return self.client.call(*args,**kwargs)
        requests=kwargs['requests'];ids=[r['env_id'] for r in requests]
        envelopes=[dict(env_idx=r['env_id'],uniwave_memory_request=r) for r in requests]
        self.client.call(func_name='update_obs_batch',obs=envelopes)
        return self.client.call(func_name='get_action_batch',obs=ids)


def native_memory_model(base_model_class):
    """Private opt-in Model class for the existing prebound WS server factory."""
    class NativeMemoryModel(base_model_class):
        def __init__(self,config):
            super().__init__(config)
            self._memory_enabled=bool(getattr(self.model.model,'memory_frames',0))
            if self._memory_enabled:
                if not config.get('memory_model_identity'):raise ValueError('Exact memory model identity required')
                self._request_noise=RequestNoise()
                self._memory_policy=CampaignServingPolicy(self.model,config['memory_model_identity'],self._request_noise)
        def update_obs_batch(self,observations):
            if not self._memory_enabled:return super().update_obs_batch(observations)
            ids=[o['env_idx'] for o in observations]
            if not ids or len(set(ids))!=len(ids):raise ValueError('Distinct native env indices required')
            self._memory_requests={o['env_idx']:snapshot(o['uniwave_memory_request']) for o in observations}
        def get_action_batch(self,indices):
            if not self._memory_enabled:return super().get_action_batch(indices)
            requests=[self._memory_requests[i] for i in indices]
            self._request_noise.generators={}
            replies=self._memory_policy.get_action_memory_batch(requests)
            return self._request_noise.attach(replies)
        def update_obs(self,observation):
            if not self._memory_enabled:return super().update_obs(observation)
            self.update_obs_batch([observation])
        def get_action(self):
            if not self._memory_enabled:return super().get_action()
            if len(self._memory_requests)!=1:raise ValueError('Singleton query requires one observation')
            return self.get_action_batch(list(self._memory_requests))[0]
        def reset(self):
            super().reset()
            self._memory_requests={}
    return NativeMemoryModel
