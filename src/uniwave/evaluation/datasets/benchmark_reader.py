"""Portable raw benchmark reader. Requires NumPy; PNG Memory also requires Pillow."""
import hashlib,io,json
from pathlib import Path
import numpy as np

class Benchmark:
    def __init__(self,root,subset='collected680',*,memory_track=None,memory_root=None):
        if memory_track not in (None,'raw_memory2_v1'):raise ValueError('Unknown explicit input track')
        if memory_root is not None and memory_track is None:raise ValueError('memory_root requires an explicit memory track')
        self.memory_track=memory_track;self.memory_root=memory_root;self._memory_companion=None

        self.root=Path(root).resolve();top=json.loads((self.root/'index.json').read_text())
        self.subset=subset;entry=top['subsets'][subset]
        if entry.get('complete') is not True:raise ValueError('Subset has not been closed')
        reference=entry['index'];self.index=self.json(reference)
        if self.index.get('complete') is not True:raise ValueError('Subset is not complete')
        self.samples={row['sample_id']:row for row in self.index['rows']}
        if len(self.samples)!=self.index['samples']:raise ValueError('Duplicate/missing sample IDs')
    def path(self,reference):
        relative=reference['path'];p=Path(relative)
        if p.is_absolute() or '..' in p.parts:raise ValueError('Only safe release-relative paths are allowed')
        p=(self.root/p).resolve()
        if not p.is_relative_to(self.root):raise ValueError('Asset escaped release root')
        return p
    def bytes(self,reference,verify=True):
        data=self.path(reference).read_bytes()
        if len(data)!=reference['bytes']:raise ValueError('Asset size changed')
        if verify and hashlib.sha256(data).hexdigest()!=reference['sha256']:raise ValueError('Asset SHA256 mismatch')
        return data
    def json(self,reference):return json.loads(self.bytes(reference))
    def arrays(self,sample_id,role='trajectory',verify=True):
        reference=self.samples[sample_id]['files'][role]
        with np.load(io.BytesIO(self.bytes(reference,verify)),allow_pickle=False) as archive:
            result={name:archive[name] for name in archive.files}
        if any(v.dtype.hasobject for v in result.values()):raise ValueError('Object arrays are forbidden')
        return result
    def raw(self,sample_id,verify=True):
        """All raw arrays, with requested commands separate from observed states."""
        data=self.arrays(sample_id,'trajectory',verify)
        data['rgb']=np.stack([self.arrays(sample_id,'rgb_'+c,verify)['rgb'] for c in ('head','left_wrist','right_wrist')])
        if data['rgb'].shape!=(3,33,480,640,3) or data['observed_states'].shape!=(33,16) or data['requested_actions'].shape!=(32,16):raise ValueError('Canonical raw shape changed')
        return data
    def example(self,sample_id,mode,verify=True,*,rgb_view='model9'):
        """Explicit input/target separation; no future observed state leaks into IDM/requested inputs."""
        data=self.raw(sample_id,verify);rgb,state,commands=data['rgb'],data['observed_states'],data['requested_actions']
        semantics=self.samples[sample_id]['target_semantics']
        if semantics not in ('achieved_eef_gripper_proxy','original_command'):raise ValueError('Unknown explicit target semantics')
        if rgb_view not in ('model9','raw33'):raise ValueError('Choose model9 or explicit separate raw33 protocol')
        ticks=np.arange(0,33,4) if rgb_view=='model9' else np.arange(33)
        initial={'rgb_initial':rgb[:,0].copy(),'state_initial':state[0].copy()}
        if mode=='policy':
            if self.subset!='training_full700' or semantics!='original_command':raise ValueError('Policy open-loop targets require training_full700')
            metadata=self.json(self.samples[sample_id]['files']['metadata'])
            inputs={**initial,'instruction':metadata['instruction']}
            targets={'requested_actions':commands.copy(),'rgb_future':rgb[:,ticks[1:]].copy()};prospective=True
        elif mode=='acwm_achieved':
            if semantics!='achieved_eef_gripper_proxy':raise ValueError('This source has no collected achieved-state target')
            inputs={**initial,'future_observed_state':state[1:].copy()};targets={'rgb_future':rgb[:,ticks[1:]].copy()};prospective=False
        elif mode=='acwm_requested':
            inputs={**initial,'requested_actions':commands.copy()};targets={'rgb_future':rgb[:,ticks[1:]].copy()};prospective=True
        elif mode=='idm':
            inputs={'rgb':rgb[:,ticks].copy(),'state_initial':state[0].copy()};targets=({'future_observed_state':state[1:].copy()} if semantics=='achieved_eef_gripper_proxy' else {'requested_actions':commands.copy()});prospective=False
        else:raise ValueError('Choose acwm_achieved, acwm_requested, idm, or training-only policy explicitly')
        return dict(sample_id=sample_id,mode=mode,protocol=mode+('_reference9' if rgb_view=='model9' else '_raw33'),rgb_ticks=ticks,reference9_comparable=rgb_view=='model9',prospective=prospective,target_semantics=semantics,inputs=inputs,targets=targets,state_gripper_measured=False,requested_gripper_semantics='requested normalized control target')
    def depth(self,sample_id,verify=True):
        """Original float32 depth_raw/validity/physics ticks; consult native depth metadata for K and quantity."""
        return self.arrays(sample_id,'depth',verify)
    def memory(self,sample_id,verify=True):
        """Opt-in native-compatible Memory2; default retains original collected reader."""
        if self.memory_track=='raw_memory2_v1':
            if self._memory_companion is None:
                from uniwave.evaluation.datasets.benchmark_memory import MemoryCompanion
                self._memory_companion=MemoryCompanion(self,self.memory_root)
            return self._memory_companion.memory(sample_id,verify)
        return self._base_memory(sample_id,verify)
    def _base_memory(self,sample_id,verify=True):
        """True available history only; reset's invalid recent role is explicitly masked."""
        if 'memory' not in self.samples[sample_id]:raise ValueError('Memory is absent for this source scope')
        value=self.samples[sample_id]['memory'];valid=np.asarray(value['valid'],dtype=bool)
        if value['history_source']=='own_reset_initial_rgb':
            initial=self.raw(sample_id,verify)['rgb'][:,0]
            images=np.stack([initial,np.zeros_like(initial)],axis=1)
        else:
            from PIL import Image
            roles=[]
            for role in value['roles']:
                roles.append(np.stack([np.asarray(Image.open(io.BytesIO(self.bytes(role['images'][camera],verify))).convert('RGB')) for camera in ('cam_head','cam_left_wrist','cam_right_wrist')]))
            images=np.stack(roles,axis=1)
        return dict(rgb=images,valid=valid,source_ticks=np.asarray(value['source_ticks']),window_control_tick=value['window_control_tick'],history_source=value['history_source'],source_capture_lossless=value.get('source_capture_lossless'))
