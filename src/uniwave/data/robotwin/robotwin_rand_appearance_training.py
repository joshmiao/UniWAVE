"""All-only new Rand RGB/PM join; original Clean source and reader stay fixed."""
from pathlib import Path
from collections import OrderedDict
import copy,hashlib
from uniwave.data.robodojo.dataset import digest_json
from uniwave.data.latent_cache import StreamLatentCache
from uniwave.data.robotwin.robotwin_selection import prefix_index
from uniwave.data.robotwin.robotwin_spatial_training import RoboTwinSpatialLatentDataset
from uniwave.data.robotwin.robotwin_training import file_digest
from uniwave.data.augmentation.robotwin_appearance import RoboTwinAppearanceSpatialDataset, read_recipe as read_clean_recipe
from uniwave.data.augmentation.robotwin_rand_geometry import RoboTwinRandGeometryStreamDataset, read_recipe as read_rand_recipe

class RoboTwinRandGeometryAllLatentDataset(RoboTwinSpatialLatentDataset):
    def __init__(self, *, appearance_config, rand_appearance_config,
                 rgb_source_identity_path, rand_rgb_cache_dir,
                 rand_pointmap_cache_dir=None, **kwargs):
        self.clean_recipe=read_clean_recipe(appearance_config)
        self.rand_recipe=read_rand_recipe(rand_appearance_config)
        if kwargs.get('view') != 'all' or not rand_rgb_cache_dir:
            raise ValueError('New Rand geometry join requires explicit All view and Rand RGB')
        if self.clean_recipe['domain']!='robotwin_clean' or self.clean_recipe['variant']!=0:
            raise ValueError('All requires original canonical Clean variant0')
        use_pm=kwargs.get('pointmap_cache_dir') is not None
        if use_pm != bool(rand_pointmap_cache_dir):
            raise ValueError('Only All+PM requires explicit new Rand PM; ordinary All forbids it')
        if kwargs.get('require_rgb_override') is not None:
            raise ValueError('New All reader sets required RGB override itself')
        super().__init__(variant_count=10,require_rgb_override=True,
                         rgb_source_identity_path=rgb_source_identity_path,**kwargs)
        expected=[r for r in self.base.rows if r['episode_index'] not in self.offsets]
        parent_vae={cache.manifest['vae_sha256'] for cache in self.base.caches.values()}
        self.rand_caches={};bindings={};geometry=sampling=None
        paths={'rgb':rand_rgb_cache_dir}
        if use_pm:paths['pointmap']=rand_pointmap_cache_dir
        for stream,path in paths.items():
            root=Path(path).resolve()
            source=RoboTwinRandGeometryStreamDataset(self.base.root,root/'source_identity.json',stream,
                variant=0,appearance_config=self.rand_recipe,sample_stride=1,tail_policy=self.base.tail_policy,
                pointmap_contract=kwargs.get('pointmap_contract') if stream=='pointmap' else None)
            if source.rows != expected:
                raise ValueError('Rand source must exactly cover ordered original All minus Clean')
            parent_files=self.base.sources[stream].source_files
            if any(parent_files.get(k)!=v for k,v in source.source_files.items()):
                raise ValueError('Rand raw source differs from corresponding parent stream')
            transform=source.contract['stream_source']['spatial_transform']
            if geometry is not None and transform != geometry:
                raise ValueError('Rand RGB/PM geometry binding differs')
            if sampling is not None and source.contract['sampling_fingerprint'] != sampling:
                raise ValueError('Rand RGB/PM compact window sampling differs')
            geometry=transform;sampling=source.contract['sampling_fingerprint']
            cache=StreamLatentCache(root,source,stream,kwargs.get('max_open_shards',4))
            if {cache.manifest.get('vae_sha256')} != parent_vae:
                raise ValueError('Rand stream VAE differs from original Action/PM')
            self.rand_caches[stream]=cache
            bindings[stream]={name:file_digest(root/name) for name in ('manifest.json','contract.json','source_identity.json')}
        self.rand_offsets,_=prefix_index(expected)
        self.contract.update(clean_appearance_recipe=self.clean_recipe,rand_appearance_recipe=self.rand_recipe,
            rand_cache_bindings=bindings,rand_geometry_binding=geometry,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            override='All Clean0 original paired cache; Rand0 new paired RGB/PM; original Action/proprio/T5')
        self.fingerprint=digest_json(self.contract)

    def _spatial_source(self,root,stream,variant,pointmap_contract):
        return RoboTwinAppearanceSpatialDataset(self.base.root,root/'source_identity.json',stream,
            variant=variant,pointmap_contract=pointmap_contract,appearance_config={**self.clean_recipe,'variant':variant})

    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        row,start=self.base.locate(index);episode=row['episode_index']
        if episode not in self.offsets:
            compact=self.rand_offsets[episode]+start
            overrides={'rgb_cache':self.rand_caches['rgb'],'rgb_index':compact}
            if 'pointmap' in self.rand_caches:
                overrides.update(pointmap_cache=self.rand_caches['pointmap'],pointmap_index=compact)
            result=self.base.get_item(index,**overrides)
            result.update(idx=int(index),rgb_variant=0)
            return result
        return super().__getitem__(index)

    def __getstate__(self):
        state=super().__getstate__();state['rand_caches']={s:copy.copy(c) for s,c in self.rand_caches.items()}
        for cache in state['rand_caches'].values():cache.open=OrderedDict()
        return state
