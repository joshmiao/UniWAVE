"""Explicit IDM RGB-condition corruption; Action noise/objective stays native."""
import hashlib
import json

import torch

IDM_CONDITION_NOISE_CONTRACT = 'idm_future_rgb_75clean_25uniform_sigma0p1_v1'
RNG_SCHEMA = 'uniwave-idm-condition-step-rank-sha256-v1'


def validate_noise_contract(value):
    if value not in (None, IDM_CONDITION_NOISE_CONTRACT):
        raise ValueError('Unsupported IDM condition-noise contract')
    return value


def noise_contract_metadata():
    return dict(schema=IDM_CONDITION_NOISE_CONTRACT, noisy_sample_probability=.25,
        noisy_sigma_uniform=[0., .1], scope='one_sigma_for_all_future_RGB_per_sample',
        fixed_clean='Memory_RGB0_Action0', RGB_condition_and_loss_mask='unchanged_condition_no_RGB_loss',
        RGB_time='native_dtype_quantized_1000_sigma_no_shift',
        RGB_mixture='FP32_from_quantized_time_div1000_then_cast_latent',
        Gaussian_epsilon='reuse_original_full_noise_RGB_slice',
        Action_PM='original_scheduler_time_FM_weight_and_EEF_selection',
        rng_schema=RNG_SCHEMA, rng_seed_fields=['mode_seed', 'global_update', 'distributed_rank'],
        advances_global_rng=False)


def sample_rgb_timesteps(batch, *, mode_seed, update, rank, device, dtype):
    if (type(batch) is not int or batch < 1 or type(mode_seed) is not int
            or type(update) is not int or update < 0 or type(rank) is not int or rank < 0):
        raise ValueError('IDM condition RNG needs batch and integer seed/update/rank')
    key=json.dumps([RNG_SCHEMA,mode_seed,update,rank],separators=(',', ':')).encode()
    seed=int.from_bytes(hashlib.sha256(key).digest()[:8],'big') & ((1 << 63)-1)
    generator=torch.Generator(device=device).manual_seed(seed)
    draws=torch.rand((batch,2),generator=generator,device=device,dtype=torch.float32)
    sigma=torch.where(draws[:,0] < .25,draws[:,1] * .1,torch.zeros_like(draws[:,1]))
    return (sigma * 1000).to(dtype=dtype)


def future_rgb_frames(layout, device=None):
    times=layout.time_indices(device)
    offset=getattr(layout,'memory_frames',0)
    return ((layout.modality_indices(device)==0) & (times > times[offset])
            & (torch.arange(len(times),device=device) >= offset))


class ConditionTimeLayout:
    """Retain RGB's condition identity while supplying its actual nonzero time."""
    def __init__(self,original,rgb_timesteps):
        self.original=original
        self.rgb_timesteps=rgb_timesteps

    def __getattr__(self,name):
        return getattr(self.original,name)

    def frame_timesteps(self,timestep):
        values=self.original.frame_timesteps(timestep).clone()
        mask=future_rgb_frames(self.original,values.device)
        values[:,mask]=self.rgb_timesteps.to(values)[:,None]
        return values


def corrupt_rgb_conditions(clean,noisy,epsilon,layout,rgb_timesteps,scheduler):
    """Called after the native condition clamp; reuse its existing epsilon."""
    if layout.stage!='idm' or clean.shape!=noisy.shape or clean.shape!=epsilon.shape:
        raise ValueError('IDM corruption requires matching full clean/noisy/epsilon shapes')
    if rgb_timesteps.shape!=(clean.shape[0],):
        raise ValueError('One RGB timestep per sample is required')
    mask=future_rgb_frames(layout,clean.device)
    result=noisy.clone()
    # Quantize native time first, then use that exact time/1000 in FP32.
    # Re-rounding sigma to BF16 would describe a different corruption level.
    sigma=(rgb_timesteps.float()/scheduler.num_train_timesteps)[:,None,None,None,None]
    mixed=((1-sigma)*clean[:,:,mask].float()+sigma*epsilon[:,:,mask].float()).to(clean.dtype)
    result[:,:,mask]=torch.where((rgb_timesteps==0)[:,None,None,None,None],clean[:,:,mask],mixed)
    return result,ConditionTimeLayout(layout,rgb_timesteps)


def idm_condition_training_loss(model,sample,*,tiled=False,stage_profiler=None):
    if validate_noise_contract(getattr(model,'idm_condition_noise_contract',None)) is None:
        raise ValueError('IDM condition corruption must be explicitly enabled')
    inputs=model.build_inputs(sample,tiled=tiled,stage_profiler=stage_profiler)
    clean,layout=inputs['latents'],inputs['layout']
    if layout.stage!='idm':raise ValueError('IDM condition noise cannot change another mode')
    scheduler=model.train_scheduler
    if scheduler.num_train_timesteps!=1000 or scheduler.shift!=5.:
        raise ValueError('IDM condition noise requires the original shift5/T1000 scheduler')
    # Preserve the original Action/global RNG order: one time, one full epsilon.
    timestep=scheduler.sample_training_t(clean.shape[0],model.device,model.torch_dtype)
    epsilon=torch.randn_like(clean)
    condition=layout.condition_frames(model.device)[None,None,:,None,None]
    noisy=torch.where(condition,clean,scheduler.add_noise(clean,epsilon,timestep))
    rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    rgb_time=sample_rgb_timesteps(clean.shape[0],mode_seed=model.mode_seed,
        update=sample['_training_update'],rank=rank,device=model.device,dtype=model.torch_dtype)
    noisy,timed_layout=corrupt_rgb_conditions(clean,noisy,epsilon,layout,rgb_time,scheduler)
    prediction=model._predict(noisy,timestep,inputs['context'],inputs['context_mask'],timed_layout)
    error=(prediction.float()-(epsilon-clean).float()).square().mean((1,3,4))
    target=inputs['valid'] & ~layout.condition_frames(model.device)[None]
    modality=layout.modality_indices(model.device)
    weight=scheduler.training_weight(timestep)
    pointmap=getattr(model,'enable_pointmap',False)
    scales=(model.loss_lambda_video,model.loss_lambda_action)
    names=('loss_video','loss_action')
    if pointmap:
        scales+=(model.loss_lambda_pointmap,);names+=('loss_pointmap',)
    losses=[model._masked_loss(error,target & (modality==index),weight)
            for index in range(len(scales))]
    total=sum(scale*loss for scale,loss in zip(scales,losses))
    metrics={name:loss.detach() for name,loss in zip(names,losses)}
    if pointmap or model.decoder_loss_weight:
        if model.decoder_loss_weight:model._configure_decoders()
        total,metrics=model._add_decoder_auxiliary(total,metrics,noisy=noisy,pred=prediction,
            clean=clean,timestep=timestep,condition=condition,sample=sample)
    metrics.update(idm_noisy_condition_fraction=(rgb_time!=0).float().mean(),
                   idm_condition_sigma_mean=rgb_time.float().mean()/1000)
    return total,metrics
