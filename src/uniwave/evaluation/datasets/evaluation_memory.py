"""Raw full-episode Memory inputs; augmentation and training latent caches excluded."""
import torch
from collections.abc import Mapping
from uniwave.data.robodojo.window_memory import memory_sources

FIELDS=('memory_video_latents','memory_valid','memory_source_ticks','window_control_tick')
def raw_memory_inputs(model,dataset,episode,start,*,frame_reader=None):
    if getattr(model,'memory_frames',0)==0:return {}
    if model.memory_frames!=2:raise ValueError('Unknown evaluation Memory structure')
    if getattr(dataset,'evaluation_memory_scope',None)!='full_original_episode':
        raise ValueError('Memory requires authenticated full episode or separately verified reset-session provenance')
    episodes=dataset.episodes
    known=(episode in episodes) if isinstance(episodes,Mapping) else (isinstance(episodes,(list,tuple)) and type(episode) is int and 0<=episode<len(episodes))
    if type(start) is not int or type(episode) is not int or not known:
        raise ValueError('Original episode/current control tick required')
    if not 0<=start<dataset.episodes[episode]['length']:raise ValueError('Memory current tick outside episode')
    if frame_reader is None:
        from uniwave.evaluation.datasets.raw_observations import initial_rgb
        frame_reader=lambda ep,tick:initial_rgb(dataset,ep,tick)
    return encode_raw_memory_roles(model,start,lambda tick:frame_reader(episode,tick))


def encode_raw_memory_roles(model,start,frame_reader):
    """Shared raw1 encoding after the caller authenticates its source scope."""
    if getattr(model,'memory_frames',0)!=2:raise ValueError('Expected two Memory roles')
    ticks,valid=memory_sources(start)
    latents=[]
    for tick in ticks:
        rgb=frame_reader(tick)
        if rgb.ndim!=4 or rgb.shape[:2]!=(1,3) or not torch.isfinite(rgb).all():
            raise ValueError('Raw Memory role must be finite [1,3,H,W]')
        # Each role is independently raw1->latent1, including duplicate anchor at T32.
        value=model._encode(rgb.unsqueeze(2))
        if value.ndim!=5 or value.shape[0]!=1 or value.shape[2]!=1 or not torch.isfinite(value).all():
            raise ValueError('Each Memory role must encode exactly one finite latent frame')
        latents.append(value)
    memory=torch.cat(latents,dim=2)
    return dict(memory_video_latents=memory,memory_valid=torch.tensor([valid],dtype=torch.bool,device=memory.device),
        memory_source_ticks=torch.tensor([ticks],dtype=torch.int64,device=memory.device),
        window_control_tick=torch.tensor([start],dtype=torch.int64,device=memory.device))


def batch_memory_inputs(rows):
    if not rows or all(not row for row in rows):return {}
    if any(set(row)!=set(FIELDS) for row in rows):raise ValueError('Mixed/missing Memory members in inference batch')
    return {key:torch.cat([row[key] for row in rows],dim=0) for key in FIELDS}

def attach_memory_protocol(report,config):
    if config['model'].get('memory_frames',0)==0:return
    report['memory_protocol']={'schema':'raw-full-episode-memory-evaluation-v1',
        'roles':['episode_anchor_0','recent_max_T_minus_32_0'],'recent_offset_controls':32,
        'validity':'anchor=True;recent=T>=32','vae_input':'each role independent raw1->latent1',
        'source_scope':'full_original_episode','augmentation':'identity',
        'current_tick':'original episode frame_index, not query counter','inputs':list(FIELDS)}
    for value in (report,report.get('contract',{})):
        if 'condition_inputs' in value:
            value['condition_inputs']=list(value['condition_inputs'])+['episode_anchor_rgb','recent_rgb_T_minus_32','memory_valid','memory_source_ticks','window_control_tick']
