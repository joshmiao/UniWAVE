"""Explicit campaign-reset window observation recipe; old defaults unchanged."""
from uniwave.data.source_layout import source_path
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from uniwave.data.robodojo.dataset import digest_json, episode_frame_indices, compose_rgb_frames
from uniwave.data.augmentation.window_rgb_color import _DojoWindowColor, DOJO_SCHEMA, RT_SCHEMA, window_parameters
from uniwave.data.robodojo.robodojo_rgb_color import read_color_recipe
from uniwave.data.augmentation.robotwin_color_jitter import apply, parameters
from uniwave.data.augmentation.robotwin_clean_spatial import RoboTwinCleanSpatialStreamDataset, transform_native, compose_float_rgb
from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset
from uniwave.data.robotwin.robotwin_adapter import CAMERAS, camera_xyz
from uniwave.representation.pointmap_geometry import SLOT_SHAPES, compose_camera_xyz
from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset
from uniwave.data.pointmap_dataset import RoboDojoPointmapDataset

SCHEMA = 'uniwave-window-observation-v2'

def read_recipe(value, domain=None):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    r = json.loads(json.dumps(value, allow_nan=False))
    expected = {'schema', 'domain', 'seed', 'probability', 'variant', 'brightness', 'contrast', 'saturation'}
    expected.add('gamma' if r.get('domain') == 'dojo' else 'hue')
    if set(r) != expected or r['schema'] != SCHEMA or r['domain'] not in ('dojo', 'robotwin_clean', 'robotwin_rand'):
        raise ValueError('Explicit window-observation v2 recipe required')
    if type(r['seed']) is not int or type(r['variant']) is not int or r['variant'] < 0 or r['probability'] != .8:
        raise ValueError('Stable integer seed/variant and exactly one .8 gate required')
    if any(r[k] != .3 for k in ('brightness', 'contrast', 'saturation')):
        raise ValueError('Original B/C/S amplitudes must remain .3')
    if r['domain'] == 'dojo':
        if r['gamma'] != .15: raise ValueError('Original Dojo gamma .15 required')
    elif r['hue'] != .05 or r['variant'] not in range(5):
        raise ValueError('Original RT hue .05 and variant0..4 required')
    if domain == 'dojo' and r['domain'] != 'dojo': raise ValueError('Domain differs')
    if domain == 'robotwin' and r['domain'] not in ('robotwin_clean','robotwin_rand'): raise ValueError('Domain differs')
    return r

def stable_seed(r, episode, start, variant, purpose):
    if type(start) is not int or start < 0 or type(variant) is not int or variant < 0:
        raise ValueError('Original nonnegative control window tick/variant required')
    key = json.dumps([SCHEMA, r['domain'], r['seed'], str(episode), start, variant, purpose], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')

def observation_parameters(r, episode, start, variant):
    r = read_recipe(r)
    rng = np.random.default_rng(stable_seed(r, episode, start, variant, 'gate'))
    enabled = bool(rng.random() < .8)
    old = {k: v for k, v in r.items() if k not in ('domain', 'probability')}
    old['schema'] = DOJO_SCHEMA if r['domain'] == 'dojo' else RT_SCHEMA
    if r['domain'] != 'dojo': old.pop('variant')
    color = window_parameters(old, episode, start, variant)
    if not enabled:
        if r['domain'] == 'dojo':
            color = {k:1. for k in ('brightness','contrast','saturation','gamma')}
        else:
            color = {**color, 'factors': {k:(0. if k=='hue' else 1.) for k in color['factors']}}
    color['enabled'] = enabled
    geom = np.random.default_rng(stable_seed(r, episode, start, variant, 'geometry'))
    scale = float(geom.uniform(.95, 1.))
    oy, ox = map(float, geom.uniform(size=2)); angle = float(geom.uniform(-5., 5.))
    h,w = round(240*scale), round(320*scale)
    spatial = enabled and r['domain'] == 'robotwin_clean'
    geometry = {'seed': stable_seed(r,episode,start,variant,'geometry'), 'enabled': spatial, 'variant': variant,
        'crop': [round(oy*(240-h)),round(ox*(320-w)),h,w] if spatial else [0,0,240,320],
        'angle_degrees': angle if spatial else 0.}
    return {'enabled': enabled, 'color': color, 'geometry': geometry}

def color_parameters(r, episode, start, variant):
    p = observation_parameters(r, episode, start, variant)['color']
    if p['enabled']: p.pop('enabled')
    return p

def binding(r):
    names = ('dataset', 'window_rgb_color', 'robodojo_rgb_color') if r['domain'] == 'dojo' else (
        'dataset', 'window_rgb_color', 'robotwin_color_jitter', 'robotwin_clean_spatial', 'pointmap_geometry', 'robotwin_adapter', 'robotwin_streams')
    # Resolve each actually imported helper: CPU candidates may overlay only owned files.
    import sys
    dependencies = {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest() for name in names}
    return {'schema':SCHEMA, 'recipe':r, 'dependency_sha256': dependencies, 'scope':'episode_id,window_control_tick,variant; all frames/cameras/memory shared',
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cache':'raw unaugmented frames only; prepared observations window-local'}

class _DojoObservation(_DojoWindowColor):
    _read_recipe = staticmethod(read_recipe)
    _window_parameters = staticmethod(color_parameters)
    _color_binding = staticmethod(binding)

class RoboDojoWindowObservationDataset(_DojoObservation, RoboDojoActionImageDataset):
    pass

class RoboDojoWindowObservationPointmapDataset(_DojoObservation, RoboDojoPointmapDataset):
    pass

class _RTObservation:
    def __init__(self, *args, window_observation_config, **kwargs):
        self.window_recipe = read_recipe(window_observation_config)
        super().__init__(*args, **kwargs)
        if self.stream not in ('rgb','pointmap'): raise ValueError('Observation RGB/PM only')
        if self.variant != self.window_recipe['variant']: raise ValueError('Recipe/cache variant mismatch')
        if self.stream == 'pointmap' and self.window_recipe['domain'] != 'robotwin_clean':
            raise ValueError('Rand PM must reuse original cache')
        shared = binding(self.window_recipe)
        if self.window_recipe['domain'] == 'robotwin_clean':
            self.contract['spatial_recipe'] = self.window_recipe
            self.contract['stream_source']['spatial_transform'] = shared
        if self.stream == 'rgb': self.contract['stream_source']['rgb_preprocess'] = shared
        self.fingerprint = digest_json(self.contract)

    def __getitem__(self, index):
        row,start = self.locate(index); episode = self.rows[row]['episode_index']
        indices,pad = episode_frame_indices(self.rows[row]['length'], start, range(0,33,4))
        ticks = list(dict.fromkeys(map(int, indices)))
        raw = {c:self.frames(episode,c,ticks) for c in CAMERAS}
        positions = {t:i for i,t in enumerate(ticks)}
        p = observation_parameters(self.window_recipe,episode,int(start),self.variant)
        color = {k:v for k,v in p['color'].items() if k not in ('scope','enabled')}
        geometry = p['geometry']; clips=[]
        for tick in indices:
            ordinal=positions[int(tick)]
            if self.stream == 'rgb':
                views=[]
                for c in CAMERAS:
                    image=raw[c][ordinal]
                    if p['enabled']: image=apply(image,color)
                    value=torch.from_numpy(image.copy()).permute(2,0,1)
                    if c=='cam_high' and geometry['enabled']: value=transform_native(value,geometry).clamp(0,255)
                    views.append(value.unsqueeze(0))
                stacked=torch.stack(views)
                prepared=(compose_float_rgb(stacked.float()) if geometry['enabled'] else compose_rgb_frames(stacked.to(torch.uint8)))[:,0]
            else:
                near,far=self.domain['valid_depth_m_exclusive']; slots=[]
                for c,(height,width) in zip(CAMERAS,SLOT_SHAPES):
                    xyz,_=camera_xyz(raw[c][ordinal],self.intrinsics[c])
                    valid=np.isfinite(xyz).all(axis=-1)&(xyz[...,2]>near)&(xyz[...,2]<far);xyz=xyz.transpose(2,0,1)
                    if c=='cam_high':
                        xyz=transform_native(xyz,geometry,nearest=True).numpy()
                        valid=transform_native(valid[None],geometry,nearest=True)[0].numpy()>.5
                    xyz=np.where(valid[None],xyz,0).astype(np.float32)
                    ys=np.floor(np.arange(height)*240/height).astype(int);xs=np.floor(np.arange(width)*320/width).astype(int)
                    slots.append((xyz[:,ys[:,None],xs[None,:]],valid[ys[:,None],xs[None,:]]))
                prepared=torch.from_numpy(compose_camera_xyz(slots,self.domain))
            clips.append(prepared)
        return {'idx':int(index),'episode_index':episode,'frame_index':start,'window_control_tick':start,
            'image_is_pad':torch.from_numpy(pad),'video' if self.stream=='rgb' else 'pointmap_video':torch.stack(clips,dim=1)}

class RoboTwinWindowObservationDataset(_RTObservation,RoboTwinStreamDataset):
    pass

class RoboTwinWindowObservationSpatialDataset(_RTObservation,RoboTwinCleanSpatialStreamDataset):
    pass

def build_encoding_dataset(args):
    if args.rgb_window_color_config or args.rgb_color_config or args.robotwin_spatial_recipe:
        raise ValueError('New schema must not mix legacy augmentation options')
    if args.stream not in ('rgb','pointmap'): raise ValueError('Only RGB/PM may be augmented')
    recipe=read_recipe(args.window_observation_config)
    if args.dataset_format=='lerobot-v21':
        if args.split!='all' or args.horizon!=32 or args.ratio!=4 or not args.source_identity:
            raise ValueError('Original LeRobot all/32/4 and explicit identity required')
        cls=RoboTwinWindowObservationSpatialDataset if recipe['domain']=='robotwin_clean' else RoboTwinWindowObservationDataset
        dataset=cls(args.dataset_root,args.source_identity,args.stream,variant=args.color_variant,
            pointmap_contract=json.loads(args.pointmap_contract.read_text()) if args.pointmap_contract else None,
            window_observation_config=recipe,max_samples=args.max_samples,
            sample_stride=args.sample_stride,tail_policy=args.tail_policy)
        if args.expected_episodes and len(dataset.episode_ids)!=args.expected_episodes: raise ValueError('Episode count mismatch')
        return dataset
    if args.stream!='rgb': raise ValueError('Dojo PM must use unchanged producer')
    recipe=read_recipe(recipe,'dojo')
    return RoboDojoWindowObservationDataset(dataset_root=args.dataset_root,split=args.split,
        rgb_window_color_config=recipe,val_set_proportion=args.val_set_proportion,split_seed=args.split_seed,
        boundary_policy=args.boundary_policy,expected_episodes=(3500 if args.expected_episodes is None else args.expected_episodes or None),
        horizon=args.horizon,action_video_freq_ratio=args.ratio,sample_stride=args.sample_stride,
        action_keyframe_stride=args.action_keyframe_stride,episode_ids=args.episodes,max_samples=args.max_samples,
        text_embedding_cache_dir=args.text_cache,require_text=False,renderer_config=args.renderer_config,
        rgb_frame_cache_size=args.rgb_frame_cache_size,source_identity_path=args.source_identity,tail_policy=args.tail_policy)

def reconstruct_cache_dataset(c, source_identity=None):
    if c.get('source_format')=='lerobot-v21':
        transform=c['stream_source'].get('spatial_transform') or c['stream_source'].get('rgb_preprocess')
        recipe=read_recipe(transform['recipe'])
        cls=RoboTwinWindowObservationSpatialDataset if recipe['domain']=='robotwin_clean' else RoboTwinWindowObservationDataset
        return cls(c['dataset_root'],source_identity or c['source_identity'],c['stream'],variant=c['variant'],
            pointmap_contract=c['pointmap_contract'],window_observation_config=recipe,max_samples=c['max_samples'],
            sample_stride=c['sample_stride'],tail_policy=c['tail_policy'])
    recipe=read_recipe(c['rgb_preprocess']['recipe'],'dojo')
    from uniwave.representation.action_codec_factory import make_action_codec,codec_renderer_config
    renderer=codec_renderer_config(make_action_codec(c['renderer_config'],require_metadata=True));renderer.pop('pack_size',None)
    memory=bool(c['rgb_preprocess'].get('memory'))
    future=RoboDojoWindowObservationDataset(dataset_root=c['dataset_root'],split=c['split'],rgb_window_color_config=recipe,
        val_set_proportion=c['val_set_proportion'],split_seed=c['split_seed'],horizon=32 if memory else c['horizon'],
        action_video_freq_ratio=c['ratio'],sample_stride=c['sample_stride'],action_keyframe_stride=c['action_keyframe_stride'],
        episode_ids=c['episodes'],max_samples=c['max_samples'],renderer_config=renderer,require_text=False,
        expected_episodes=None,boundary_policy='error' if not c['excluded_episode_ids'] else 'exclude',
        source_identity_path=source_identity,tail_policy=c['tail_policy'])
    if memory:
        from uniwave.data.robodojo.window_memory import RoboDojoWindowMemoryEncodingDataset
        return RoboDojoWindowMemoryEncodingDataset(future)
    return future
