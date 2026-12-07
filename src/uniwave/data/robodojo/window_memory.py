"""Dojo memory roles use independent raw1->latent1 in the normal shard encoder."""
import copy
import hashlib
from pathlib import Path
import torch
from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset, digest_json
from uniwave.data.robodojo.robodojo_rgb_color import apply_color
from uniwave.data.augmentation.window_observation import read_recipe, observation_parameters, binding
from uniwave.data.latent_cache import StreamLatentCache

def memory_sources(window_control_tick):
    if type(window_control_tick) is not int or window_control_tick < 0:
        raise ValueError('Nonnegative original control tick required')
    return [0,max(0,window_control_tick-32)],[True,window_control_tick>=32]

class RoboDojoWindowMemoryEncodingDataset(torch.utils.data.Dataset):
    """Flat cache index=2*future window index+role; future starts remain unchanged."""
    def __init__(self,future):
        self.future=future;self.window_recipe=read_recipe(future.window_recipe,'dojo')
        self.raw=copy.copy(future)
        self.raw.video_sample_indices=[0]
        self.horizon=0;self.ratio=future.ratio
        self.episode_ids=future.episode_ids;self.excluded_episode_ids=future.excluded_episode_ids
        outer=future.contract
        self.contract=copy.deepcopy(outer.get('base_contract',outer))
        self.contract['horizon']=0
        self.contract['rgb_preprocess']={**binding(self.window_recipe),
            'memory':{'schema':'uniwave-dojo-window-memory-v1','implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'future_stream_fingerprint':None,
                'future_window_contract':{k:self.contract[k] for k in ('horizon','ratio','sample_stride','tail_policy')},
                'roles':['episode_anchor_0','recent_max_control_T_minus_32_0'],
                'valid':'anchor=True;recent=T>=32','index':'2*future_index+role',
                'vae_input':'each role independent raw1; never future clip temporal latent'}}
        from uniwave.data.latent_cache import stream_contract
        self.contract['rgb_preprocess']['memory']['future_stream_fingerprint']=digest_json(stream_contract_view(future))
        self.contract['rgb_preprocess']['memory']['future_window_contract']['horizon']=future.horizon
        self.fingerprint=digest_json(self.contract)
    def __len__(self):return 2*len(self.future)
    def locate(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        episode,t=self.future.locate(index//2)
        return episode,2*int(t)+index%2
    def _rgb(self,episode,packed_start):
        t,role=divmod(int(packed_start),2);sources,_=memory_sources(t)
        raw=RoboDojoActionImageDataset._rgb(self.raw,episode,sources[role])
        p=observation_parameters(self.window_recipe,episode,t,self.window_recipe['variant'])
        if not p['enabled']:return raw.clone()
        return apply_color(((raw+1)*.5).permute(1,0,2,3),p['color']).permute(1,0,2,3)*2-1
    def __getitem__(self,index):
        episode,packed=self.locate(index);t,role=divmod(packed,2);ticks,valid=memory_sources(t)
        return {'idx':int(index),'video':self._rgb(episode,packed),'episode_index':episode,
            'window_control_tick':t,'memory_role':role,'memory_source_tick':ticks[role],'memory_valid':valid[role]}

def stream_contract_view(future):
    from uniwave.data.latent_cache import stream_contract
    outer=future.contract
    if 'base_contract' not in outer:return stream_contract(future,'rgb')
    proxy=copy.copy(future);proxy.contract=outer['base_contract']
    return stream_contract(proxy,'rgb')

class RoboDojoWindowMemoryDataset(torch.utils.data.Dataset):
    """Opt-in strict memory join; future RGB/Action/PM/T5 caches stay shared."""
    def __init__(self,*,dataset,memory_cache_dir,max_open_shards=4):
        if not memory_cache_dir:raise ValueError('memory=True requires an explicit complete memory cache')
        self.dataset=dataset;self.source=RoboDojoWindowMemoryEncodingDataset(dataset)
        self.memory=StreamLatentCache(memory_cache_dir,self.source,'rgb',max_open_shards)
        rgb=getattr(dataset,'rgb_cache',None)
        if rgb is None or self.memory.manifest['vae_sha256']!=rgb.manifest['vae_sha256']:
            raise ValueError('Memory/future RGB VAE identity differs or future RGB missing')
        self.contract={**dataset.contract,'memory_cache':{'stream_contract':self.memory.manifest['stream_contract'],
            'vae_sha256':self.memory.manifest['vae_sha256'],'root':str(self.memory.root)}}
        self.fingerprint=digest_json(self.contract)
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):
        result=dict(self.dataset[index]);episode,t=self.dataset.locate(index)
        ticks,valid=memory_sources(int(t))
        latents=[self.memory[2*index+role] for role in range(2)]
        if any(tuple(v.shape)!=(48,1,24,20) for v in latents):raise ValueError('Memory role must be single latent frame')
        result.update(memory_video_latents=torch.cat(latents,dim=1),memory_valid=torch.tensor(valid,dtype=torch.bool),
            memory_source_ticks=torch.tensor(ticks,dtype=torch.int64),window_control_tick=int(t))
        return result
    def __getattr__(self,name):
        if name=='dataset':raise AttributeError(name)
        return getattr(self.dataset,name)
