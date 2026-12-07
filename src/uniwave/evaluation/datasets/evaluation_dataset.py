"""Explicit raw-source evaluation dispatch; training augmentation is never replayed."""
from collections import OrderedDict
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from uniwave.data.robodojo.dataset import PROMPT,compose_rgb_frames,digest_json
from uniwave.evaluation.datasets.evaluation_config import target_in
from uniwave.representation.pointmap_geometry import SLOT_SHAPES

def _load_robotwin_readers():
    """Import raw RT readers only when constructing the raw RT dataset."""
    global CAMERAS,NumericEpisodeReader,URDFKinematics,camera_xyz,NativeDecoder,stat_identity,load_selection,StrictNativeDecoder
    if 'StrictNativeDecoder' in globals(): return
    from uniwave.data.robotwin.robotwin_adapter import CAMERAS,NumericEpisodeReader,URDFKinematics,camera_xyz
    from uniwave.data.robotwin.robotwin_streams import NativeDecoder,stat_identity
    from uniwave.data.robotwin.robotwin_selection import load_selection

    class StrictNativeDecoder(NativeDecoder):
        """Eval-only PTS validation; NativeDecoder's training defaults are unchanged."""
        def get(self, requested):
            requested=list(map(int,requested));missing=[i for i in requested if i not in self.frames]
            if not hasattr(self,"pts_ticks"):self.pts_ticks={}
            if missing and (min(missing)<=self.last or (self.last==-1 and min(missing)>0)):
                self.container.seek(int(min(missing)/50/float(self.stream.time_base)),stream=self.stream,backward=True)
                self.iterator=iter(self.container.decode(video=0));self.last=-1
            previous=self.last if self.last>=0 else None
            if missing:
                for frame in self.iterator:
                    if frame.pts is None:raise ValueError('Native video frame lacks PTS')
                    tick=float(frame.pts*self.stream.time_base)*50
                    index=round(tick)
                    if abs(tick-index)>1e-4:raise ValueError('PTS is not on declared50Hz grid')
                    if previous is not None and index!=previous+1:raise ValueError('Duplicate or missing native video tick')
                    previous=index
                    value=frame.to_ndarray() if self.depth else frame.to_ndarray(format='rgb24')
                    if value.shape!=((240,320) if self.depth else (240,320,3)) or value.dtype!=(np.uint16 if self.depth else np.uint8):
                        raise ValueError('Native grid/dtype changed')
                    self.frames[index]=value;self.pts_ticks[index]=tick;self.last=index
                    if index>=max(missing):break
            if not all(i in self.frames for i in requested):raise ValueError('Requested native tick absent')
            result=[self.frames[i] for i in requested]
            while len(self.frames)>128:
                evicted,_=self.frames.popitem(last=False);self.pts_ticks.pop(evicted,None)
            return result


from uniwave.evaluation.datasets.evaluation_config import (
    ROBOTWIN_APPEARANCE_FACTORIES, ROBOTWIN_FACTORIES, DOJO_FACTORIES, evaluation_domain,
)

from uniwave.evaluation.datasets.evaluation_config import evaluation_leaf


def is_robotwin(config):
    return evaluation_domain(config) == 'robotwin'


def evaluation_dataset(config, *, require_text=True, pointmap=False, bind_depth_sources=False, **kwargs):
    if is_robotwin(config):
        return RoboTwinRawEvaluationDataset(config,pointmap=pointmap,bind_depth_sources=bind_depth_sources)
    target=evaluation_leaf(config).get('_target_')
    # Dojo historical resolved factories remain explicit rather than guessed from paths.
    from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset
    from uniwave.evaluation.datasets.raw_inputs import dataset_kwargs
    if not target_in(target, DOJO_FACTORIES):
        raise ValueError('Unknown evaluation dataset factory: '+str(target))
    if pointmap:
        from uniwave.data.pointmap_dataset import RoboDojoPointmapDataset
        train=evaluation_leaf(config)
        if (not config['model'].get('enable_pointmap')
                or train.get('pointmap_contract') != config['model'].get('pointmap_contract')):
            raise ValueError('PM evaluation requires matching model and dataset domains')
        pm_kwargs={key:train[key] for key in ('pointmap_source_index','pointmap_contract','pointmap_vae_sha256',
            'pointmap_expected_episodes','pointmap_require_owned_sources') if key in train}
        pm_kwargs["pointmap_frame_cache_size"]=0;pm_kwargs.update(kwargs)
        value=RoboDojoPointmapDataset(**dataset_kwargs(config,require_text=require_text),**pm_kwargs)
        value.evaluation_memory_scope='full_original_episode'
        return value
    value=RoboDojoActionImageDataset(**dataset_kwargs(config,require_text=require_text))
    value.evaluation_memory_scope='full_original_episode'
    return value


def context_for_window(dataset, episode, start):
    if hasattr(dataset,'context_for_window'):
        return dataset.context_for_window(episode,start)
    return dataset._context(episode)


def generation_seed(window, base, local_index):
    return base+window.get('generation_seed_index',local_index)




class RoboTwinRawEvaluationDataset:
    adapter_id='robotwin_lerobot_v21_raw_v1'
    def __init__(self,config,*,pointmap=None,bind_depth_sources=False):
        self.require_depth_sources=bool(config["model"].get("enable_pointmap")) if pointmap is None else bool(pointmap)
        self.require_depth_sources=self.require_depth_sources or bool(bind_depth_sources)
        _load_robotwin_readers()
        from uniwave.representation.action_codec_factory import make_action_codec
        from uniwave.data.robotwin.robotwin_text import RoboTwinTextCache
        from uniwave.evaluation.admission.evaluation_pointmap_contract import validate_pointmap_contract
        self.config=config;train=evaluation_leaf(config);self.root=Path(train['dataset_root']).resolve()
        self.info=json.loads((self.root/'meta/info.json').read_text())
        if self.info['codebase_version']!='v2.1' or self.info['fps']!=50:raise ValueError('Expected nativeRT v2.1/50fps declaration')
        self.inventory_path=Path(train['source_identity_path']);self.inventory=json.loads(self.inventory_path.read_text())
        if self.inventory['dataset_root']!=str(self.root) or self.inventory['stream']!='action':raise ValueError('Foreign numeric inventory')
        for name,ref in self.inventory['metadata'].items():
            if stat_identity(self.root/name)!=ref['identity']:raise ValueError('Source metadata stat changed')
        self.episodes={r['episode_index']:r for r in self.inventory['episodes']};self.episode_ids=sorted(self.episodes)
        selected,self.selection=load_selection(train['selection_path'],self.inventory_path)
        mapping_path=Path(self.selection['mapping_source']['path']);mapping=json.loads(mapping_path.read_text())
        from uniwave.data.robotwin.robotwin_selection import load_task_mapping
        clean_ids=set(self.selection['episode_ids'])
        self.task_episode_map=load_task_mapping(mapping_path,self.inventory['episodes'],clean_episode_ids=sorted(clean_ids))
        task_map=mapping['task_map']
        self.cohorts={ep:'clean' if ep in clean_ids else 'rand' for ep in self.episode_ids}
        from uniwave.data.robotwin.robotwin_adapter import read_target_protocol
        self.protocol_path=Path(train['target_protocol']).resolve(strict=True)
        self.protocol=read_target_protocol(self.protocol_path)
        self.fk=URDFKinematics(self.protocol['reference_files'][1]['path'])
        self.codec=make_action_codec(config['model'].get('renderer_config') or train['renderer_config'])
        if self.codec.pack_size!=4:raise ValueError('RawRT evaluation requires its trainedpack4 contract')
        self.horizon=32;self.ratio=4;self.action_video_freq_ratio=4;self.action_keyframe_stride=1
        self.pointmap_contract=config['model'].get('pointmap_contract')
        if self.pointmap_contract is not None:self.pointmap_contract=validate_pointmap_contract(self.pointmap_contract)
        inventory_path=(Path(train['rgb_source_identity_path']) if target_in(train.get('_target_'), ROBOTWIN_APPEARANCE_FACTORIES | {'uniwave_v2.window_observation_training.RoboTwinWindowObservationLatentDataset'}) else Path(train['rgb_cache_dir'])/'source_identity.json')
        self.rgb_inventory=json.loads(inventory_path.read_text())
        if self.rgb_inventory['dataset_root']!=str(self.root):raise ValueError('Foreign RGB inventory')
        intrinsic_bytes=(self.root/'meta/camera_intrinsics.json').read_bytes()
        self.intrinsics_sha256=self.inventory['metadata']['meta/camera_intrinsics.json']['sha256']
        if hashlib.sha256(intrinsic_bytes).hexdigest()!=self.intrinsics_sha256:
            raise ValueError('Native intrinsics SHA differs from recorded numeric inventory')
        self.intrinsics=json.loads(intrinsic_bytes)
        self.bound_video_stats={}

        self.text=RoboTwinTextCache(self.root,train['text_embedding_cache_dir'],train['text_inventory'])
        self.readers=OrderedDict();self.decoders=OrderedDict()
        self.contract={'dataset_adapter':self.adapter_id,'dataset_root':str(self.root),
          'numeric_inventory_sha256':hashlib.sha256(self.inventory_path.read_bytes()).hexdigest(),
          'rgb_native_source_identity':digest_json({k:self.rgb_inventory[k] for k in ('metadata','source_files','episodes')}),
          'mapping_source':self.selection['mapping_source'],'task_episode_map':task_map,
          'target_protocol_sha256':hashlib.sha256(self.protocol_path.read_bytes()).hexdigest(),
          'text_identity':self.text.text_identity,'augmentation':{'color':'identity','spatial':'identity'},
          'horizon':32,'ratio':4,'video_offsets':list(range(0,33,4)),
          'sampling':'complete_future_no_padding','physical_rate_verified':False}
        self.source_identity=digest_json(self.contract)
        self.evaluation_memory_scope='full_original_episode'
        view=train.get('view')
        if view not in ('clean','all'):raise ValueError('Explicit Clean/All training view required')
        self.training_ids=set(self.episode_ids if view=='all' else clean_ids)
        self.training_binding={'view':view,'episode_count':len(self.training_ids),
          'episode_ids_sha256':digest_json(sorted(self.training_ids)),
          'selection_sha256':self.selection['selection_sha256'],
          'augmentation_variants':5 if view=='clean' else 1,
          'cnn_initialization':config['model'].get('action_decoder'),
          'augmentation_cache_contracts':{}}
        if target_in(train.get('_target_'), ROBOTWIN_APPEARANCE_FACTORIES):
            variants=train.get('rgb_variant_cache_dirs') or {}
            if not variants:raise ValueError('Appearance evaluation requires explicit training RGB variants')
            variant_ids=sorted(map(int,variants))
            if len(set(variant_ids))!=len(variant_ids):raise ValueError('Duplicate appearance variant IDs')
            if view=='all' and variant_ids!=[0]:raise ValueError('All appearance training requires exactly Clean variant0')
            self.training_binding.update(augmentation_variants=len(variant_ids),
                augmentation_variant_ids=variant_ids,num_epochs=config['num_epochs'],
                dataset_factory=train['_target_'],appearance_config=train['appearance_config'],
                rand_appearance_config=train.get('rand_appearance_config'),
                action_cache_dir=train['action_cache_dir'],target_protocol=str(self.protocol_path),
                renderer_config=config['model'].get('renderer_config') or train['renderer_config'],
                pointmap_contract=self.pointmap_contract)
            for stream in ('rgb','pointmap'):
                root=train.get('rand_'+stream+'_cache_dir')
                if root:
                    path=Path(root)/'contract.json'
                    self.training_binding['augmentation_cache_contracts']['rand:'+stream]={
                        'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        # Bind training augmentation metadata only; raw labels never load these latents.
        for stream in ('rgb','pointmap'):
            for variant,root in (train.get(stream+'_variant_cache_dirs') or {}).items():
                path=Path(root)/'contract.json'
                self.training_binding['augmentation_cache_contracts'][stream+':'+str(variant)]={
                    'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


    def _reader(self,ep):
        if ep not in self.episodes:raise ValueError('Unknown source episode')
        if ep not in self.readers:
            rel=f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet'
            self.readers[ep]=NumericEpisodeReader(self.root/rel,self.fk,self.protocol['arms'],
              expected_sha256=self.inventory['source_parquet_sha256'][rel],expected_stat=self.inventory['source_files'][rel],include_task_index=True)
            if len(self.readers[ep].state)!=self.episodes[ep]['length']:raise ValueError('Numeric length changed')
            if len(self.readers)>4:self.readers.popitem(last=False)
        self.readers.move_to_end(ep);return self.readers[ep]

    def validate_window(self,ep,start):
        if type(start) is not int or ep not in self.episodes or not 0<=start<=self.episodes[ep]['length']-33:
            raise ValueError('Raw evaluation requires a complete33-state/9-frame window')

    def numeric_window(self,ep,start):
        self.validate_window(ep,start);w=self._reader(ep).window(start)
        if any(w[k].any() for k in ('action_is_pad','image_is_pad','proprio_is_pad')):raise ValueError('Complete future window padded')
        return torch.from_numpy(w['action'].copy()),torch.from_numpy(w['proprio'].copy())

    def window_info(self,ep,start):
        self.validate_window(ep,start);task=int(self._reader(ep).task_indices[start]);self.text.context(task)
        with self.text.tasks_path.open('rb') as handle:
            handle.seek(int(self.text.task_offsets[task]));row=json.loads(handle.readline())
        text=row['task'];prompt=PROMPT.format(task=text);key=hashlib.sha256(prompt.encode()).hexdigest()
        return {'episode_index':ep,'frame_index':start,'task_name':self.task_episode_map[ep],
          'task_index':task,'task_text':text,'task':text,'task_text_sha256':hashlib.sha256(text.encode()).hexdigest(),
          'prompt_sha256':key,'t5_entry_sha256':self.text.text_entries[key]['sha256'],'cohort':self.cohorts[ep],
          'requested_ticks':list(range(start,start+33,4)),'complete_future':True,
          'numeric_source_sha256':self.inventory['source_parquet_sha256'][f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet']}

    def context_for_window(self,ep,start,*,expected_task_index=None):
        self.validate_window(ep,start);task=int(self._reader(ep).task_indices[start])
        if expected_task_index is not None and expected_task_index!=task:raise ValueError('Task identity differs from window start')
        return self.text.context(task)

    def bind_manifest_sources(self,manifest):
        # Called only after prepare_manifest exact-validates the locked panel.
        if manifest['source_identity']!=self.source_identity:
            raise ValueError('Manifest source differs from raw adapter')
        self.bound_video_stats={ref['path']:ref['stat'] for row in manifest['windows']
                                for ref in row['video_source_refs']}

    def frames(self,ep,camera,ticks,depth=False):
        kind,ext=('depth_ffv1','mkv') if depth else ('images','mp4')
        rel=f'videos/chunk-{ep//1000:03d}/observation.{kind}.{camera}/episode_{ep:06d}.{ext}'
        if depth and rel not in self.bound_video_stats:
            raise ValueError('Depth GT requires its exact-validated fixed manifest binding')
        expected=self.bound_video_stats[rel] if rel in self.bound_video_stats else self.rgb_inventory['source_files'][rel]
        if stat_identity(self.root/rel)!=expected:
            raise ValueError('Video source differs from the recorded manifest/inventory stat')
        if rel not in self.decoders:
            self.decoders[rel]=StrictNativeDecoder(self.root/rel,expected,depth)
            if len(self.decoders)>6:self.decoders.popitem(last=False)[1].close()
        self.decoders.move_to_end(rel);return self.decoders[rel].get(ticks)

    def _rgb(self,ep,start):
        self.validate_window(ep,start);ticks=list(range(start,start+33,4))
        views=[torch.from_numpy(np.stack(self.frames(ep,c,ticks))).permute(0,3,1,2) for c in CAMERAS]
        return compose_rgb_frames(torch.stack(views))

    def initial_rgb(self,ep,start):
        self.validate_window(ep,start)
        views=[torch.from_numpy(self.frames(ep,c,[start])[0].copy()).permute(2,0,1)[None] for c in CAMERAS]
        return compose_rgb_frames(torch.stack(views))[:,0][None]

    def source_geometry(self,ep,start):
        self.validate_window(ep,start)
        if self.pointmap_contract is None:raise ValueError('Explicit trainedPM domain required')
        ticks=list(range(start,start+33,4));near,far=self.pointmap_contract['valid_depth_m_exclusive'];clips=[];masks=[]
        for camera,(h,w) in zip(CAMERAS,SLOT_SHAPES):
            values=[];valids=[]
            ys=np.floor(np.arange(h)*240/h).astype(int);xs=np.floor(np.arange(w)*320/w).astype(int)
            for depth in self.frames(ep,camera,ticks,True):
                xyz,_=camera_xyz(depth,self.intrinsics[camera]);valid=(xyz[...,2]>near)&(xyz[...,2]<far)
                values.append(xyz[ys[:,None],xs[None,:]].transpose(2,0,1));valids.append(valid[ys[:,None],xs[None,:]])
            clips.append(np.stack(values,axis=1));masks.append(np.stack(valids))
        return np.concatenate((clips[0],np.concatenate(clips[1:],axis=3)),axis=2),np.concatenate((masks[0],np.concatenate(masks[1:],axis=2)),axis=1)

    def result_source_binding(self,windows):
        return {'data_scope':'robotwin_raw_source_diagnostic','training_source':self.training_binding,
          'camera_intrinsics_sha256':self.intrinsics_sha256,
          'training_episode_overlap':sum(w['episode_index'] in self.training_ids for w in windows),
          'balanced_cohort_aggregation':('Clean/Rand equal weight; not natural All-source population frequency'
            if {w['cohort'] for w in windows}=={'clean','rand'} else
            'Declared '+','.join(sorted({w['cohort'] for w in windows}))+' source cohort only; no absent-cohort score'),
          'cohorts':{cohort:{'selected_windows':sum(w['cohort']==cohort for w in windows),
            'training_episode_overlap':sum(w['cohort']==cohort and w['episode_index'] in self.training_ids for w in windows),
            'pixels_identical_to_training':False,'strict_ood_claim':False} for cohort in ('clean','rand') if any(w['cohort']==cohort for w in windows)}}

    def close(self):
        for decoder in self.decoders.values():decoder.close()
        self.decoders.clear();self.readers.clear();self.text.texts.clear()
