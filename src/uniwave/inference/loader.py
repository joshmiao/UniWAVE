"""Load the selected native run for inference, including its own trained CNN.

Training controls remain intact during strict checkpoint loading. Evaluation
then disables parameter gradients without changing the model's saved objective.
"""
from copy import deepcopy
from pathlib import Path
import importlib
import os

CAMPAIGN_TARGET='uniwave_v2.campaign_model.CampaignDecoderAuxUniWAVEV2.from_wan22_pretrained'
CAMPAIGN_PM_TARGET='uniwave_v2.campaign_model.CampaignPointMapDecoderAuxUniWAVEV2.from_wan22_pretrained'


FACTORIES = {
    CAMPAIGN_TARGET, CAMPAIGN_PM_TARGET,
    'uniwave_v2.model.UniWAVEV2.from_wan22_pretrained',
    'uniwave_v2.auxiliary.FrozenDecoderAuxUniWAVEV2.from_wan22_pretrained',
    'uniwave_v2.auxiliary.DecoderAuxUniWAVEV2.from_wan22_pretrained',
    'uniwave_v2.pointmap_model.PointMapUniWAVEV2.from_wan22_pretrained',
    'uniwave_v2.pointmap_auxiliary.PointMapDecoderAuxUniWAVEV2.from_wan22_pretrained',
}


# Resolve only these previously admitted, implemented factory names.
# The old whitelist also named absent UniWAVEV2PointMap; do not alias it. Scientific/config
# identities remain legacy strings; only the instantiation import path moves.
FACTORY_IMPORT_PATHS = {'uniwave_v2.campaign_model.CampaignDecoderAuxUniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.campaign_model.CampaignDecoderAuxUniWAVEV2.from_wan22_pretrained',
 'uniwave_v2.campaign_model.CampaignPointMapDecoderAuxUniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.campaign_model.CampaignPointMapDecoderAuxUniWAVEV2.from_wan22_pretrained',
 'uniwave_v2.model.UniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.model.UniWAVEV2.from_wan22_pretrained',
 'uniwave_v2.auxiliary.FrozenDecoderAuxUniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.auxiliary.FrozenDecoderAuxUniWAVEV2.from_wan22_pretrained',
 'uniwave_v2.auxiliary.DecoderAuxUniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.auxiliary.DecoderAuxUniWAVEV2.from_wan22_pretrained',
 'uniwave_v2.pointmap_model.PointMapUniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.pointmap_model.PointMapUniWAVEV2.from_wan22_pretrained',
 'uniwave_v2.pointmap_auxiliary.PointMapDecoderAuxUniWAVEV2.from_wan22_pretrained': 'uniwave_v2.models.pointmap_auxiliary.PointMapDecoderAuxUniWAVEV2.from_wan22_pretrained'}
LEGACY_FACTORY_TARGETS = {new: old for old, new in FACTORY_IMPORT_PATHS.items()}
FACTORY_IMPORT_PATHS = {old: new.replace('uniwave_v2.', 'uniwave.').replace('UniWAVEV2', 'UniWAVE')
                        for old, new in FACTORY_IMPORT_PATHS.items()}
LEGACY_FACTORY_TARGETS.update({new: old for old, new in FACTORY_IMPORT_PATHS.items()})
PM_DATA_IMPORT_PATHS = {'uniwave_v2.robotwin_training.RoboTwinLatentDataset': 'uniwave_v2.data.robotwin.robotwin_training.RoboTwinLatentDataset',
 'uniwave_v2.robotwin_training.RoboTwinSelectedLatentDataset': 'uniwave_v2.data.robotwin.robotwin_training.RoboTwinSelectedLatentDataset',
 'uniwave_v2.robotwin_spatial_training.RoboTwinSpatialLatentDataset': 'uniwave_v2.data.robotwin.robotwin_spatial_training.RoboTwinSpatialLatentDataset',
 'uniwave_v2.robotwin_appearance_training.RoboTwinAppearanceLatentDataset': 'uniwave_v2.data.robotwin.robotwin_appearance_training.RoboTwinAppearanceLatentDataset',
 'uniwave_v2.robotwin_rand_appearance_training.RoboTwinRandGeometryAllLatentDataset': 'uniwave_v2.data.robotwin.robotwin_rand_appearance_training.RoboTwinRandGeometryAllLatentDataset',
 'uniwave_v2.window_observation_training.RoboTwinWindowObservationLatentDataset': 'uniwave_v2.data.augmentation.window_observation_training.RoboTwinWindowObservationLatentDataset'}
LEGACY_PM_DATA_TARGETS = {new: old for old, new in PM_DATA_IMPORT_PATHS.items()}
LEGACY_PM_DATA_TARGETS.update({new.replace('uniwave_v2.', 'uniwave.'): old
                             for old, new in PM_DATA_IMPORT_PATHS.items()})


def _legacy_factory_target(target):
    return LEGACY_FACTORY_TARGETS.get(target, target)


def read_config(path):
    import yaml
    raw = Path(path).read_text()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or not isinstance(config.get('model'), dict) or 'defaults' in config or '${' in raw:
        raise ValueError('Use a resolved run config.yaml')
    from uniwave.assets import resolve_asset_references
    return resolve_asset_references(config, config_directory=Path(path).expanduser().resolve().parent)


def timing(config):
    from uniwave.representation.action_timing import ActionTiming
    from uniwave.evaluation.datasets.evaluation_config import evaluation_source
    model, data = config['model'], evaluation_source(config)['leaf']
    horizon = int(data['num_frames'])-1 if data.get('num_frames') is not None else int(data.get('horizon',32))
    ratio, stride = int(model.get('action_video_freq_ratio',4)), int(model.get('action_keyframe_stride',1))
    ActionTiming(horizon=horizon,stride=stride)
    if ratio <= 0 or ratio % stride or horizon % (4*ratio):
        raise ValueError('Timing must form complete VAE groups')
    if int(data.get('action_keyframe_stride',1)) != stride or int(data.get('action_video_freq_ratio',ratio)) != ratio:
        raise ValueError('Data/model action timing differs')
    return dict(horizon=horizon,action_video_freq_ratio=ratio,action_keyframe_stride=stride,
                pack_size=ratio//stride,raw_frames=1+horizon//ratio,latent_frames=1+horizon//(4*ratio))


def codec_for(config):
    from uniwave.representation.action_codec_factory import make_action_codec
    domain=timing(config);renderer=dict(config['model'].get('renderer_config') or {})
    if int(renderer.get('pack_size',domain['pack_size'])) != domain['pack_size']:
        raise ValueError('Renderer/time packing differs')
    renderer['pack_size']=domain['pack_size']
    return make_action_codec(renderer)


def validate_native(config, payload):
    from uniwave.representation.action_codec_factory import codec_renderer_config
    from types import SimpleNamespace
    from uniwave.training.contracts import pure_method
    pure_method(config['model'])
    codec=codec_for(config);domain=timing(config)
    if payload.get('uniwave_schema') not in (1,2,3) or not payload.get('dit'):
        raise ValueError('Expected a native UniWAVE checkpoint with DiT weights')
    if payload.get('stage') != config['model'].get('stage','joint'):
        raise ValueError('Checkpoint/config stage differs')
    if (payload.get('action_video_freq_ratio') != domain['action_video_freq_ratio'] or
        payload.get('action_keyframe_stride',1 if payload['uniwave_schema']==1 else None) != domain['action_keyframe_stride'] or
        payload.get('renderer_config') != codec_renderer_config(codec)):
        raise ValueError('Checkpoint/config renderer or timing differs')
    if config['model'].get('action_decoder') is not None and not payload.get('action_decoder'):
        raise ValueError('Configured run CNN is missing from its checkpoint')
    model=config['model'];target=_legacy_factory_target(model.get('_target_'))
    from uniwave.models.sequence import validate_attention_contract, validate_conditional_attention_contract
    if payload.get('attention_contract') != validate_attention_contract(model.get('attention_contract')):
        raise ValueError('Checkpoint/config attention contract differs')
    if payload.get('conditional_attention_contract') != validate_conditional_attention_contract(model.get('conditional_attention_contract')):
        raise ValueError('Checkpoint/config conditional attention contract differs')
    pointmap_aux_target='uniwave_v2.pointmap_auxiliary.PointMapDecoderAuxUniWAVEV2.from_wan22_pretrained'
    if target and ('.auxiliary.' in target or target==pointmap_aux_target or target in (CAMPAIGN_TARGET,CAMPAIGN_PM_TARGET)):
        from uniwave.models.auxiliary import DecoderAuxUniWAVE
        legacy=target.endswith('FrozenDecoderAuxUniWAVEV2.from_wan22_pretrained')
        fields=dict(aux_decoder_mode=model.get('aux_decoder_mode','frozen' if legacy else 'joint'),
            decoder_loss_weight=float(model.get('decoder_loss_weight',0.0)),
            decoder_max_sigma=float(model.get('decoder_max_sigma',0.5)),
            aux_max_samples_per_rank=model.get('aux_max_samples_per_rank',2),
            aux_decode_batch_size=model.get('aux_decode_batch_size',1),
            loss_lambda_video=float(model.get('loss_lambda_video',1.0)),
            loss_lambda_action=float(model.get('loss_lambda_action',1.0)))
        if target in (pointmap_aux_target,CAMPAIGN_PM_TARGET):
            from uniwave.models.pointmap_auxiliary import PointMapDecoderAuxUniWAVE
            expected=PointMapDecoderAuxUniWAVE._auxiliary_contract(SimpleNamespace(**fields))
        else:
            expected=DecoderAuxUniWAVE._auxiliary_contract(SimpleNamespace(**fields))
        if target in (CAMPAIGN_TARGET,CAMPAIGN_PM_TARGET):
            from uniwave.models.campaign_model import CampaignMixin
            from uniwave.training.campaign_modes import normalize_probabilities
            regime=model.get('training_regime','plain'); memory=model.get('memory_frames',0)
            seed=model.get('mode_seed',0); cap=model.get('aux_global_sample_cap',32)
            schedule = model.get('training_schedule')
            if schedule is not None:
                from uniwave.training.training_schedule import normalize_schedule
                if regime != 'mixed' or model.get('mode_probabilities') is not None:
                    raise ValueError('Four-branch native inference requires Mixed and no legacy probabilities')
                schedule = normalize_schedule(schedule)
            if (regime not in ('plain','mixed') or type(memory) is not int or memory not in (0,1,2)
                    or type(seed) is not int or type(cap) is not int or cap < 1
                    or (model.get('stage','joint')!='joint') or fields['aux_decoder_mode']!='joint'
                    or (regime=='mixed' and model.get('mode_probabilities') is None and schedule is None)
                    ):
                raise ValueError('Invalid new-campaign model contract')
            campaign=SimpleNamespace(training_regime=regime,memory_frames=memory,mode_seed=seed,
                stage=model.get('stage','joint'),aux_global_sample_cap=cap,mode_probabilities=normalize_probabilities(model.get('mode_probabilities') or (1,0,0)),
                attention_contract=model.get('attention_contract'),
                conditional_attention_contract=validate_conditional_attention_contract(model.get('conditional_attention_contract')))
            campaign.idm_condition_noise_contract = None
            if model.get('idm_condition_noise_contract') is not None:
                from uniwave.models.idm_condition_noise import validate_noise_contract
                campaign.idm_condition_noise_contract = validate_noise_contract(model['idm_condition_noise_contract'])
            from uniwave.training.training_schedule import validate_async_noise_contract
            campaign.async_noise_contract = validate_async_noise_contract(model.get('async_noise_contract'))
            if model.get('mode_prompt_contract') is not None or model.get('mode_prompt_cache') is not None:
                from uniwave.data.mode_prompts import validate_contract, cache_identity
                if regime != 'mixed':
                    raise ValueError('Generic mode prompt contract is restricted to Mixed models')
                campaign.mode_prompt_contract = validate_contract(model.get('mode_prompt_contract'))
                campaign.mode_prompt_cache = cache_identity(model.get('mode_prompt_cache'))
            if schedule is not None:
                campaign.training_schedule = schedule
            expected['campaign']=CampaignMixin.campaign_contract(campaign)
        if not (legacy and payload.get('auxiliary_contract') is None) and payload.get('auxiliary_contract') != expected:
            raise ValueError('Checkpoint auxiliary objective differs from the resolved run')
    elif payload.get('auxiliary_contract') is not None:
        raise ValueError('An auxiliary checkpoint requires its original model factory')
    if model.get('enable_pointmap') or payload['uniwave_schema']==3:
        from uniwave.representation.pointmap_geometry import validate_pointmap_contract
        from uniwave.data.robodojo.dataset import digest_json
        data_target = config.get('data',{}).get('train',{}).get('_target_')
        if LEGACY_PM_DATA_TARGETS.get(data_target, data_target) in (
                'uniwave_v2.robotwin_training.RoboTwinLatentDataset',
                'uniwave_v2.robotwin_training.RoboTwinSelectedLatentDataset',
                'uniwave_v2.robotwin_spatial_training.RoboTwinSpatialLatentDataset',
                'uniwave_v2.robotwin_appearance_training.RoboTwinAppearanceLatentDataset',
                'uniwave_v2.robotwin_rand_appearance_training.RoboTwinRandGeometryAllLatentDataset',
                'uniwave_v2.window_observation_training.RoboTwinWindowObservationLatentDataset'):
            # Match the normal model's audited versioned domain normalization.
            import json
            contract=model.get('pointmap_contract')
            if (not isinstance(contract,dict) or not isinstance(contract.get('schema'),str)
                    or not contract['schema']):
                raise ValueError('Enabled Point Map requires an audited, versioned pointmap_contract')
            contract=json.loads(json.dumps(contract,sort_keys=True,separators=(',',':'),allow_nan=False))
        else:
            contract=validate_pointmap_contract(model.get('pointmap_contract'))
        if (target not in ('uniwave_v2.pointmap_model.PointMapUniWAVEV2.from_wan22_pretrained',pointmap_aux_target,CAMPAIGN_PM_TARGET)
                or model.get('enable_pointmap') is not True or payload['uniwave_schema']!=3
                or payload.get('modalities')!=['video','action','pointmap']
                or payload.get('pointmap_conditioning')!='predict_all_v1'
                or payload.get('pointmap_contract')!=contract
                or payload.get('pointmap_contract_sha256')!=digest_json(contract)
                or not model.get('pointmap_vae_sha256')
                or payload.get('pointmap_vae_sha256')!=model['pointmap_vae_sha256']):
            raise ValueError('Checkpoint Point Map domain/conditioning differs from the resolved run')
    return codec,domain


def load_model(config, checkpoint, *, device='cuda', load_text_encoder=False,
               external_decoder=None, allow_decoder_override=False, inference_profile=None, model_root=None):
    import torch
    from uniwave.representation.action_decoder import ActionImageDecoder,load_action_decoder
    from uniwave.assets import resolve_asset_references
    config=read_config(config) if isinstance(config,(str,Path)) else resolve_asset_references(config)
    from uniwave.assets import configure_model_assets
    from uniwave.training.contracts import pure_method
    configure_model_assets(config, model_root=model_root)
    inference_method = pure_method(config['model'])
    kwargs=dict(config['model']);target=_legacy_factory_target(kwargs.pop('_target_'))
    if target not in FACTORIES:
        raise ValueError(f'Unsupported inference factory: {target}')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    codec,domain=validate_native(config,payload)
    has_decoder=bool(payload.get('action_decoder'))
    if external_decoder and has_decoder and not allow_decoder_override:
        raise ValueError('Run contains a trained CNN; omit external decoder or explicitly request an override ablation')
    if has_decoder:
        cnn=ActionImageDecoder(codec)
        cnn.load_state_dict(payload['action_decoder'],strict=True)
        kwargs['action_decoder']=cnn
    elif kwargs.get('action_decoder') is None:
        kwargs.pop('action_decoder',None)
    del payload
    kwargs.update(device=device,load_text_encoder=load_text_encoder,skip_dit_load_from_pretrain=True)
    module_name,class_name,method=FACTORY_IMPORT_PATHS[target].rsplit('.',2)
    factory=getattr(getattr(importlib.import_module(module_name),class_name),method)
    model=factory(**kwargs)
    model.load_checkpoint(str(checkpoint),component_scope='all')
    if external_decoder:
        model.action_decoder=load_action_decoder(external_decoder,device=device,codec=codec)
    model.eval().requires_grad_(False)
    # Keep the native training stage/hash contract intact; choose only the
    # omitted-stage inference default from the actual single-objective recipe.
    model.inference_stage = 'joint' if inference_method == 'policy' else inference_method
    model.evaluation_decoder_source=('external_override' if has_decoder and external_decoder else
                                     'embedded_run' if has_decoder else 'external' if external_decoder else 'none')
    from uniwave.inference.profiles import install_model_inference
    from uniwave.inference.text_cache import install_default_text_cache
    install_model_inference(model, inference_profile)
    install_default_text_cache(model)
    return model
