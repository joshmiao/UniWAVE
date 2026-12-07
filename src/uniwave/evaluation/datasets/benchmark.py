"""Adapter for the SHA-bound public RoboDojo fixed NPZ benchmark.

Preserves requested-vs-achieved targets, source ticks and explicit Memory roles.
Training700 contains no Point Map ground truth. Collected680 calibration is read
only by source_geometry after inference; none of it becomes a model condition.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from uniwave.evaluation.datasets.benchmark_reader import Benchmark
from uniwave.data.robodojo.dataset import compose_rgb_frames,PROMPT
from uniwave.representation.action_codec_factory import make_action_codec


class FixedBenchmarkDataset:
    def __init__(self,root,config,*,subset,stage,action_condition='requested',sample_ids=None):
        if subset not in ('training_full700','collected680'):raise ValueError('Unknown published benchmark subset')
        if action_condition not in ('requested','achieved'):raise ValueError('Explicit requested/achieved ACWM condition required')
        if stage=='policy' and subset!='training_full700':raise ValueError('Published Policy targets exist only for training_full700')
        if action_condition=='achieved' and (stage!='acwm' or subset!='collected680'):
            raise ValueError('Achieved conditioning is retrospective ACWM on collected680 only')
        self.root=Path(root).resolve(strict=True);self.config=config;self.stage=stage;self.action_condition=action_condition
        self.reader=Benchmark(root,subset,memory_track='raw_memory2_v1' if config['model'].get('memory_frames',0) else None)
        declared=list(self.reader.samples)
        ordered_path=self.root/'ordered_samples.json'
        ordered=json.loads(ordered_path.read_text())
        ordered_rows=[row for row in ordered['rows'] if row['subset']==subset]
        if [row['sample_id'] for row in ordered_rows]!=declared or ordered['counts'][subset]!=len(declared):
            raise ValueError('Subset index differs from the authoritative ordered sample list')
        self.ordered_sha256=hashlib.sha256(ordered_path.read_bytes()).hexdigest()
        self.data_revision=ordered['data_revision']
        selected=declared if sample_ids is None else list(sample_ids)
        if not selected or len(set(selected))!=len(selected) or any(s not in self.reader.samples for s in selected):
            raise ValueError('Explicit unique sample IDs must belong to the fixed subset')
        self.sample_ids=selected;self.full_population=selected==declared;self._cached_id=None;self._cached_raw=None
        self.episode_ids=list(range(len(selected)));self.episodes={i:{'length':33} for i in self.episode_ids}
        self.codec=make_action_codec(config['model']['renderer_config']);self.info={'fps':25}
        self.pointmap_contract=config['model'].get('pointmap_contract')
        self.pointmap_ground_truth_available=subset=='collected680'
        self.source_identity=hashlib.sha256((self.root/'index.json').read_bytes()).hexdigest()
        self.contexts=None;self.windows=[]
        for i,sid in enumerate(selected):
            source=self.reader.samples[sid];semantics=source['target_semantics']
            if semantics not in ('original_command','achieved_eef_gripper_proxy'):raise ValueError('Unknown target semantics')
            cohort='training_full700' if subset=='training_full700' else source['profile']+'_'+source['branch']
            source_selector=source['source'] if subset=='training_full700' else source
            seed_index=source_selector['manifest_index'] if subset=='training_full700' else source_selector['scene_index']
            if type(seed_index) is not int or seed_index<0:raise ValueError('Original generation seed index missing')
            self.windows.append(dict(episode_index=i,frame_index=0,task=source['task'],task_name=source['task'],
                sample_id=sid,cohort=cohort,target_semantics=semantics,generation_seed_index=seed_index,source_selector=({k:source_selector[k] for k in ('episode_index','frame_index','manifest_index')} if subset=='training_full700' else {'scene_index':seed_index,'scene_id':source['scene_id']}),
                instruction=source['instruction']))

    def manifest(self,path,count=None):
        if count is not None and count!=len(self.windows):raise ValueError('Fixed population count differs; select --sample-ids explicitly for a diagnostic')
        value=dict(schema='uniwave-public-fixed-benchmark-windows-v1',source_identity=self.source_identity,
            subset=self.reader.subset,full_population=self.full_population,num_windows=len(self.windows),
            data_revision=self.data_revision,ordered_samples_sha256=self.ordered_sha256,
            action_condition=self.action_condition,stage=self.stage,windows=self.windows,
            cohort_windows={c:sum(w['cohort']==c for w in self.windows) for c in dict.fromkeys(w['cohort'] for w in self.windows)},
            pointmap_ground_truth_available=self.pointmap_ground_truth_available)
        path=Path(path)
        if path.exists():
            if json.loads(path.read_text())!=value:raise ValueError('Fixed benchmark manifest changed')
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
        return value

    def _raw(self,episode,start):
        if start!=0 or episode not in self.episodes:raise ValueError('Fixed source windows cannot shift')
        sid=self.sample_ids[episode]
        if sid!=self._cached_id:
            raw=self.reader.raw(sid)
            for key in ('action_is_pad','state_is_pad','rgb_is_pad'):
                if key not in raw or raw[key].any():raise ValueError('Fixed evaluation requires all original unpadded GT')
            if raw['rgb'].dtype!=np.uint8 or not np.array_equal(raw['model_rgb_ticks'],np.arange(0,33,4)):
                raise ValueError('Raw RGB dtype/ticks changed')
            if not np.isfinite(raw['observed_states']).all() or not np.isfinite(raw['requested_actions']).all():
                raise ValueError('Nonfinite fixed GT')
            self._cached_id,self._cached_raw=sid,raw
        return self._cached_raw

    def numeric_window(self,episode,start):
        raw=self._raw(episode,start);semantics=self.windows[episode]['target_semantics']
        achieved=(self.stage=='idm' and semantics=='achieved_eef_gripper_proxy') or (self.stage=='acwm' and self.action_condition=='achieved')
        commands=raw['observed_states'][1:] if achieved else raw['requested_actions']
        return torch.tensor(commands,dtype=torch.float32),torch.tensor(raw['observed_states'],dtype=torch.float32)

    def _rgb(self,episode,start):
        raw=self._raw(episode,start)['rgb'][:,::4]
        return compose_rgb_frames(torch.from_numpy(raw.copy()).permute(0,1,4,2,3))

    def context_for_window(self,episode,start):
        if self.stage!='policy':raise ValueError('Conditional tasks must use the model generic mode context')
        model=getattr(self,'model',None)
        if model is None:raise ValueError('Bind the selected model before requesting Policy text')
        context,mask=model.encode_prompt([PROMPT.format(task=self.windows[episode]['instruction'])])
        return context[0],mask[0]

    def bind_model(self,model):
        self.model=model

    def memory_inputs(self,model,episode,start):
        if getattr(model,'memory_frames',0)==0:return {}
        if model.memory_frames!=2:raise ValueError('Fixed public input track requires two Memory roles')
        memory=self.reader.memory(self.sample_ids[episode])
        images=memory['rgb']
        if images.shape!=(3,2,480,640,3):raise ValueError('Unexpected public Memory shape')
        latents=[]
        for i in range(2):
            rgb=compose_rgb_frames(torch.from_numpy(images[:,i:i+1].copy()).permute(0,1,4,2,3))
            latent=model._encode(rgb.unsqueeze(0))
            if latent.ndim!=5 or latent.shape[0]!=1 or latent.shape[2]!=1 or not torch.isfinite(latent).all():
                raise ValueError('Each Memory role must encode one finite latent frame')
            latents.append(latent)
        value=torch.cat(latents,dim=2)
        return dict(memory_video_latents=value,memory_valid=torch.as_tensor(memory['valid'][None],device=value.device,dtype=torch.bool),
            memory_source_ticks=torch.as_tensor(memory['source_ticks'][None],device=value.device,dtype=torch.int64),
            window_control_tick=torch.tensor([memory['window_control_tick']],device=value.device,dtype=torch.int64))

    def source_geometry(self,episode,start):
        if not self.pointmap_ground_truth_available:raise ValueError('training_full700 has no depth GT')
        if start!=0:raise ValueError('Fixed geometry cannot shift')
        from uniwave.representation.pointmap_geometry import sampled_camera_xyz_m,SLOT_SHAPES
        sid=self.sample_ids[episode];source=self.reader.samples[sid]
        depth=self.reader.depth(sid);metadata=self.reader.json(source['provenance']['native_depth_metadata'])
        if metadata['quantity']!='camera_z_m' or metadata['cameras']!=['cam_head','cam_left_wrist','cam_right_wrist']:
            raise ValueError('Unknown native depth quantity/camera order')
        if depth['depth_raw'].shape!=(3,33,480,640) or not np.array_equal(depth['ticks'],np.arange(33)):
            raise ValueError('Unexpected native depth shape/ticks')
        xyz=[];valid=[]
        for tick in range(0,33,4):
            frame=metadata['frames'][tick]
            if frame['tick']!=tick or not frame['same_observation_rgb_depth_state'] or not frame['no_intervening_physics']:
                raise ValueError('Depth calibration is not from the matching RGB/state boundary')
            slots=[];masks=[]
            for camera_index,(camera,shape) in enumerate(zip(metadata['cameras'],SLOT_SHAPES)):
                value,mask=sampled_camera_xyz_m(depth['depth_raw'][camera_index,tick],frame['cameras'][camera]['K'],shape,self.pointmap_contract)
                slots.append(value);masks.append(mask)
            xyz.append(np.concatenate((slots[0],np.concatenate(slots[1:],axis=2)),axis=1))
            valid.append(np.concatenate((masks[0],np.concatenate(masks[1:],axis=1)),axis=0))
        return np.stack(xyz,axis=1),np.stack(valid)

    def result_source_binding(self,windows):
        return dict(data_scope=self.reader.subset,full_fixed_population=self.full_population,
            action_condition=self.action_condition if self.stage=='acwm' else None,
            prospective_condition=self.action_condition=='requested' if self.stage=='acwm' else None,
            state_gripper_measured=False,pointmap_ground_truth_available=self.pointmap_ground_truth_available,
            input_track='raw_memory2_v1' if self.config['model'].get('memory_frames',0) else 'base',
            fixed_source_index_sha256=self.source_identity,ordered_samples_sha256=self.ordered_sha256,data_revision=self.data_revision)

    def memory_protocol(self):
        from uniwave.evaluation.datasets.evaluation_memory import FIELDS
        return dict(schema='public-fixed-raw-memory2-evaluation-v1',input_track='raw_memory2_v1',
            roles=['episode_anchor_0','recent_max_T_minus_32_0'],recent_offset_controls=32,
            validity='anchor=True;recent=T>=32; reset-session recent=False',
            vae_input='each role independent raw1->latent1; invalid recent duplicates own tick0',
            source_scope='original_episode_exact_source_frames' if self.reader.subset=='training_full700' else 'per-sample declared history; own reset session where applicable',
            current_tick='verified companion window_control_tick',augmentation='identity',inputs=list(FIELDS))

    def close(self):
        self._cached_raw=None;self.contexts=None
