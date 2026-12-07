"""Rand-only geometry opt-in; original Clean source bytes remain untouched."""
from uniwave.data.source_layout import source_path
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from uniwave.data.augmentation.robotwin_appearance import parameters as appearance_parameters, stable_seed, apply_appearance
from uniwave.data.robotwin.robotwin_adapter import CAMERAS, camera_xyz
from uniwave.data.augmentation.robotwin_clean_spatial import transform_native, compose_float_rgb
from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset
from uniwave.data.robodojo.dataset import digest_json, episode_frame_indices
from uniwave.representation.pointmap_geometry import SLOT_SHAPES, compose_camera_xyz

SCHEMA = 'uniwave-robotwin-window-appearance-v4-rand-geometry-v1'
CANONICAL_RECIPE = json.loads('{"schema":"uniwave-robotwin-window-appearance-v4-rand-geometry-v1","seed":20261013,"appearance":{"total_gate":false,"brightness":[0.7,1.3],"contrast":[0.7,1.3],"saturation":[0.7,1.3],"gamma":[0.8,1.2],"hue":0.0,"rgb_gain":{"probability":0.7,"channel_range":[0.9,1.1],"normalize":"divide_by_arithmetic_mean_of_three_gains"},"shadow":{"probability":0.7,"center_x":[0.0,1.0],"center_y":[0.0,1.0],"sigma":[0.25,0.6],"depth":[0.15,0.35],"grid":"linspace_0_1_inclusive_per_axis","field":"1-depth*exp(-((x-cx)^2+(y-cy)^2)/(2*sigma^2))"},"blur":{"probability":0.3,"sigma_native_pixels":[0.1,1.0],"kernel":"2*round(3*sigma)+1","implementation":"torchvision.transforms.functional.gaussian_blur","padding":"torchvision_reflect"},"disabled":["exposure","gaussian_noise","style","fourier","background_replacement"],"order":["rgb_gain","shadow","clamp_0_1","brightness","contrast","saturation","clamp_0_1","gamma","clamp_0_1","blur","geometry","existing_camera_composition"],"contrast_center":"current_per_frame_all_CHW_mean","grayscale_weights":[0.2989,0.587,0.114],"arithmetic":"FP32_RGB_0_1; no_intermediate_uint8_quantization","sharing":{"all_frames":"identical_sampled_parameters_and_fields","all_cameras":["brightness","contrast","saturation","gamma","rgb_gain_gate_and_three_gains","shadow_gate","blur_gate_and_sigma"],"per_camera":["shadow_center_sigma_depth"]}},"geometry":{"probability_clean":0.5,"probability_rand":0.5,"camera":"cam_high","crop_side_scale":[0.95,1.0],"rotation_degrees":[-3.0,3.0],"crop_integer_rounding":"round_size_and_offset_times_remaining_extent","offset_y":[0.0,1.0],"offset_x":[0.0,1.0],"order":"crop_resize_rotate_no_expand","native_hw":[240,320],"rgb_interpolation":"bilinear_align_false_antialias_resize","xyz_mask_interpolation":"nearest_same_geometry","xyz_components":"unchanged_original_camera_coordinates","rotation_border":"rgb_fixed_127.5_of_255_pm_invalid_xyz","sharing":"all_frames_and_RGB_PM_exact_same_geometry","independent_of":"all_appearance_component_gates"},"randomness":{"seed_key":["schema","domain","seed","str(episode_index)","window_control_tick","variant","purpose"],"encoding":"json.dumps(list,separators=(comma,colon)); SHA256 first8bytes big-endian; numpy.random.default_rng","purposes":["color","rgb_gain","shadow_gate","shadow:cam_high","shadow:cam_left_wrist","shadow:cam_right_wrist","blur","geometry"],"draw_order":{"color":["brightness","contrast","saturation","gamma"],"rgb_gain":["gate","r","g","b"],"shadow_gate":["gate"],"shadow:camera":["x","y","sigma","depth"],"blur":["gate","sigma"],"geometry":["gate","scale","offset_y","offset_x","angle"]},"draw_disabled_component_parameters":true,"epoch_in_seed":false,"training_mode_in_seed":false,"seed_schema":"uniwave-robotwin-window-appearance-v4"},"views":{"clean":{"domain":"robotwin_clean","variants":[0,1,2,3,4,5,6,7,8,9]},"all":{"clean_domain":"robotwin_clean","rand_domain":"robotwin_rand","variants":[0],"clean_variant0_shared_with_clean":true}},"sampling":{"rgb_control_offsets":[0,4,8,12,16,20,24,28,32],"action_horizon":32,"sample_stride":1,"tail_policy":"fastwam_repeat_last","original_population_and_boundaries":"unchanged"},"pointmap":"geometry_only; never_apply_any_appearance_component","domain":"robotwin_rand","variant":0}')

def read_recipe(value):
    if isinstance(value,(str,Path)):value=json.loads(Path(value).read_text())
    recipe=json.loads(json.dumps(value,allow_nan=False))
    if (type(recipe.get('seed')) is not int or type(recipe.get('variant')) is not int
            or recipe != CANONICAL_RECIPE):
        raise ValueError('Exact signed Rand geometry variant0 recipe required')
    return recipe

def parameters(recipe,episode,start,variant):
    read_recipe(recipe)
    if variant != 0:raise ValueError('Rand geometry only variant0')
    p=appearance_parameters(recipe,episode,start,variant)
    rng=np.random.default_rng(stable_seed(recipe,episode,start,variant,'geometry'))
    enabled=bool(rng.random()<.5);scale=float(rng.uniform(.95,1.))
    oy,ox=map(float,rng.uniform(size=2));angle=float(rng.uniform(-3.,3.))
    h,w=round(240*scale),round(320*scale)
    p['geometry']={'enabled':enabled,'variant':variant,'seed':stable_seed(recipe,episode,start,variant,'geometry'),
        'crop':[round(oy*(240-h)),round(ox*(320-w)),h,w] if enabled else [0,0,240,320],
        'angle_degrees':angle if enabled else 0.}
    return p

def binding(recipe):
    names=('dataset','robotwin_clean_spatial','pointmap_geometry','robotwin_adapter','robotwin_streams','robotwin_appearance')
    return {'schema':SCHEMA,'recipe':recipe,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'dependency_sha256':{n:hashlib.sha256(source_path(n).read_bytes()).hexdigest() for n in names},
        'scope':'Rand window variant0; same appearance seeds; Head RGB/PM paired geometry; native XYZ axes unchanged',
        'cache':'unaugmented raw frame decode only; no augmented tick reuse'}

class RoboTwinRandGeometryStreamDataset(RoboTwinStreamDataset):
    def __init__(self,*args,appearance_config,variant=0,**kwargs):
        self.appearance_recipe=read_recipe(appearance_config)
        if variant != 0:raise ValueError('Rand geometry only variant0')
        super().__init__(*args,variant=0,**kwargs)
        if self.stride != 1:raise ValueError('Rand geometry preserves every original start')
        shared=binding(self.appearance_recipe)
        self.contract['spatial_recipe']=self.appearance_recipe
        self.contract['stream_source']['spatial_transform']=shared
        if self.stream=='rgb':self.contract['stream_source']['rgb_preprocess']=shared
        self.fingerprint=digest_json(self.contract)

    def __getitem__(self,index):
        row,start=self.locate(index);episode=self.rows[row]['episode_index']
        indices,pad=episode_frame_indices(self.rows[row]['length'],start,range(0,33,4))
        ticks=list(dict.fromkeys(map(int,indices)));raw={c:self.frames(episode,c,ticks) for c in CAMERAS};positions={t:i for i,t in enumerate(ticks)}
        p=parameters(self.appearance_recipe,episode,int(start),self.variant);geometry=p['geometry'];prepared={}
        appearances={c:apply_appearance(np.stack(raw[c]),c,p) for c in CAMERAS} if self.stream=='rgb' else None
        for tick in ticks:
            ordinal=positions[tick]
            if self.stream=='rgb':
                views=[]
                for c in CAMERAS:
                    value=appearances[c][ordinal]
                    if c=='cam_high' and geometry['enabled']:value=transform_native(value,geometry).clamp(0,255)
                    views.append(value.unsqueeze(0))
                prepared[tick]=compose_float_rgb(torch.stack(views).float())[:,0]
            else:
                near,far=self.domain['valid_depth_m_exclusive'];slots=[]
                for c,(height,width) in zip(CAMERAS,SLOT_SHAPES):
                    xyz,_=camera_xyz(raw[c][ordinal],self.intrinsics[c]);valid=np.isfinite(xyz).all(-1)&(xyz[...,2]>near)&(xyz[...,2]<far);xyz=xyz.transpose(2,0,1)
                    if c=='cam_high':
                        xyz=transform_native(xyz,geometry,nearest=True).numpy();valid=transform_native(valid[None],geometry,nearest=True)[0].numpy()>.5
                    xyz=np.where(valid[None],xyz,0).astype(np.float32)
                    ys=np.floor(np.arange(height)*240/height).astype(int);xs=np.floor(np.arange(width)*320/width).astype(int)
                    slots.append((xyz[:,ys[:,None],xs[None,:]],valid[ys[:,None],xs[None,:]]))
                prepared[tick]=torch.from_numpy(compose_camera_xyz(slots,self.domain))
        return {'idx':int(index),'episode_index':episode,'frame_index':start,'window_control_tick':start,'image_is_pad':torch.from_numpy(pad),
            'video' if self.stream=='rgb' else 'pointmap_video':torch.stack([prepared[int(t)] for t in indices],dim=1)}

def build_encoding_dataset(args):
    if (args.window_observation_config or args.rgb_window_color_config or args.rgb_color_config or args.robotwin_spatial_recipe or args.window_memory
        or args.split!='all' or args.tail_policy!='fastwam_repeat_last' or args.val_set_proportion!=0 or args.boundary_policy!='error' or args.episodes is not None or args.action_keyframe_stride!=1
        or args.dataset_format!='lerobot-v21' or args.stream not in ('rgb','pointmap') or args.horizon!=32 or args.ratio!=4 or args.sample_stride!=1 or not args.source_identity):
        raise ValueError('Explicit v4 RT RGB/PM full32/4/stride1 source only; no legacy options')
    recipe=read_recipe(args.robotwin_appearance_config)
    cls=RoboTwinRandGeometryStreamDataset
    dataset=cls(args.dataset_root,args.source_identity,args.stream,variant=args.color_variant,
        appearance_config=recipe,pointmap_contract=json.loads(args.pointmap_contract.read_text()) if args.pointmap_contract else None,
        max_samples=args.max_samples,sample_stride=args.sample_stride,tail_policy=args.tail_policy)
    if args.expected_episodes and len(dataset.episode_ids)!=args.expected_episodes:raise ValueError('Episode count differs')
    return dataset

def reconstruct_cache_dataset(c,source_identity=None):
    transform=c['stream_source'].get('spatial_transform') or c['stream_source'].get('rgb_preprocess')
    recipe=read_recipe(transform['recipe'])
    cls=RoboTwinRandGeometryStreamDataset
    return cls(c['dataset_root'],source_identity or c['source_identity'],c['stream'],variant=c['variant'],appearance_config=recipe,
        pointmap_contract=c['pointmap_contract'],max_samples=c['max_samples'],sample_stride=c['sample_stride'],tail_policy=c['tail_policy'])
