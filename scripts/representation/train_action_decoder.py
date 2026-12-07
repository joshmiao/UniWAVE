"""Single-GPU, all-command CNN fitting from immutable VAE reconstruction shards.

Every patch is visited once per epoch. One CPU prefetch thread overlaps the next
shard read; there is no real holdout or additional training framework. Checkpoints
resume at a completed-shard boundary, with optimizer and RNG states preserved.
"""
from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from uniwave.representation.action_codec import quaternion_to_matrix
from uniwave.representation.action_timing import ActionTiming
from uniwave.representation.action_decoder import ActionImageDecoder, load_action_decoder
from uniwave.data.latent_cache import publish_json, sync_directory
from scripts.representation.prepare_action_decoder import D, SAMPLE_SHAPE, inspect_reconstruction_shard, load_numerics, plan_digest, read_plan


def atomic_torch(path, value):
    temporary = path.with_suffix(path.suffix+'.partial')
    torch.save(value, temporary)
    with temporary.open('rb') as handle: os.fsync(handle.fileno())
    os.replace(temporary, path); sync_directory(path.parent)


def read_images(root, receipt, *, window_indices=None):
    array = inspect_reconstruction_shard(root/'shards', receipt)
    if window_indices is not None:
        if not window_indices or len(set(window_indices)) != len(window_indices) or any(type(i) is not int or not 0 <= i < len(array) for i in window_indices):
            raise ValueError("Selected reconstruction window indices differ")
        array = array[window_indices]
    return torch.from_numpy(array.copy()).view(torch.bfloat16)


def iter_shards(root, manifest, ordinals):
    """At most two decoded shards in host memory, one asynchronous read ahead."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        if '_evaluation_window_indices' in manifest:
            keep = set(manifest['_evaluation_window_indices'])
            iterator = (i for i in ordinals if any(manifest['shards'][i]['start'] <= n < manifest['shards'][i]['stop'] for n in keep))
        elif '_analysis_window_indices' in manifest:
            keep=manifest['_analysis_window_indices'];iterator=(i for i in ordinals if any(manifest['shards'][i]['start']<=n<manifest['shards'][i]['stop']for n in keep))
        elif '_selection_ids' in manifest:
            from uniwave.data.robotwin.robotwin_selection import selected_shard
            keep=manifest['_selected_shard_ordinals']
            iterator=(ordinal for ordinal in ordinals if ordinal in keep)
        else:
            iterator=iter(ordinals)
        ordinal = next(iterator, None)
        def read(ordinal):
            receipt = manifest['shards'][ordinal]
            ids = None if '_evaluation_window_indices' not in manifest else [i - receipt['start'] for i in sorted(keep) if receipt['start'] <= i < receipt['stop']]
            return read_images(root, receipt, window_indices=ids)
        future = None if ordinal is None else executor.submit(read, ordinal)
        while future is not None:
            images = future.result(); current = ordinal
            ordinal = next(iterator, None)
            future = None if ordinal is None else executor.submit(read, ordinal)
            receipt=manifest['shards'][current]
            if '_evaluation_window_indices' in manifest:
                ids = [i for i in sorted(keep) if receipt['start'] <= i < receipt['stop']]
                receipt = dict(receipt, _selected_windows=[manifest['_evaluation_parent_windows'][i] for i in ids], _selected_global_indices=ids)
            elif '_selection_ids' in manifest:
                receipt,images=selected_shard(receipt,images,manifest)
            if '_analysis_window_indices'in manifest:
                ids=[i for i in range(receipt['start'],receipt['stop'])if i in manifest['_analysis_window_indices']];receipt=dict(receipt);receipt['_selected_windows']=[manifest['_analysis_parent_windows'][i]for i in ids];receipt['_selected_global_indices']=ids;images=images[[i-receipt['start']for i in ids]]
            yield current,receipt,images


def labels(plan, receipt, numeric):
    selected = receipt.get('_selected_windows',plan['windows'][receipt['start']:receipt['stop']])
    return (torch.stack([numeric[e]['action'][s:s+32] for e, s in selected]),
            torch.stack([numeric[e]['state'][s] for e, s in selected]))


def patch_data(codec, images, target, device):
    target = ActionTiming(32,4//codec.pack_size).select_keyframes(target)
    frames = images.to(device).flatten(0, 1).float()
    patches = codec.split_patches((frames+1)/2).reshape(-1, 3, codec.tile_height, codec.tile_width)
    centres = codec.project(target.reshape(-1, codec.pack_size, 16).to(device)).reshape(-1, getattr(codec,'marker_count',3), 2)
    grip = target.reshape(-1, codec.pack_size, 2, 8)[..., 7, None].expand(-1, -1, -1, 3).reshape(-1).to(device)
    if any(not bool(torch.isfinite(v).all()) for v in model.parameters()):
        raise ValueError('Nonfinite CNN parameters; reconstruction cannot continue')
    timing=ActionTiming(32,plan.get('action_keyframe_stride',1))
    model.eval(); errors = {k: [] for k in ('position_mm', 'rotation_deg', 'tool_direction_deg', 'gripper_abs', 'binary_correct', 'valid', 'edge', 'moving')}
    axis_abs = torch.zeros(2, 3, 2, dtype=torch.float64); axis_sq = torch.zeros_like(axis_abs)
    axis_max = torch.zeros_like(axis_abs); axis_count = 0
    rule_errors = {k: [] for k in ('position_mm', 'rotation_deg', 'tool_direction_deg', 'gripper_abs')}
    begun = time.monotonic()
    lo = torch.tensor(codec.config.bounds_min); hi = torch.tensor(codec.config.bounds_max)
    scale = torch.stack([(hi-lo)[:, list(v)] for v in codec.projections], 1) / torch.tensor((codec.tile_width-1, codec.tile_height-1)) * 1000
    first_invalid = None
    glyph_masks = []
    evaluated_windows = []
    with torch.no_grad():
        for ordinal, receipt, images in iter_shards(root, manifest, range(len(manifest['shards']))):
            target, initial = labels(plan, receipt, numeric)
            window_ids = receipt.get('_selected_windows', plan['windows'][receipt['start']:receipt['stop']])
            if len(window_ids) != len(target):
                raise ValueError('Evaluated window identities differ from target count')
            evaluated_windows.extend(window_ids)
            patches, gt_centres, _ = patch_data(codec, images, target, device)
            outputs = [model.predict_patches(x.float()) for x in patches.split(eval_batch_size)]
            centres = torch.cat([v[0] for v in outputs]).reshape(-1, codec.pack_size, 2, 3, 3, 2)
            grip = torch.cat([v[1] for v in outputs]).reshape(-1, codec.pack_size, 2, 3)
            sparse = codec.actions_from_centres(centres, grip).reshape(len(target),timing.num_keyframes,16).cpu()
            key_arms = sparse.reshape(len(target),timing.num_keyframes,2,8)
            key_valid = torch.isfinite(key_arms).all(-1) & ((key_arms[...,3:7].norm(dim=-1)-1).abs()<1e-3) & (key_arms[...,7]>=-1e-4) & (key_arms[...,7]<=1+1e-4)
            safe = torch.where(key_valid[...,None],key_arms,initial.reshape(-1,1,2,8)).flatten(-2)
            pred = timing.expand(safe, initial)
            expanded_valid = timing.expand_validity(key_valid)
            if deployment_metrics:
                rule_pixels, glyph = codec.decode(images.to(device).flatten(0,1).float(), normalized=True, return_diagnostics=True)
                rule_sparse = rule_pixels.reshape(len(target), timing.num_keyframes, 16).cpu()
                glyph_masks.append(timing.expand_validity(glyph['valid_arm'].reshape(len(target), timing.num_keyframes, 2).cpu()))
            p, t = pred.reshape(-1, 32, 2, 8), target.reshape(-1, 32, 2, 8)
            valid = torch.isfinite(p).all(-1) & ((p[..., 3:7].norm(dim=-1)-1).abs() < 1e-3) & (p[..., 7]>=-1e-4) & (p[..., 7]<=1+1e-4)
            valid = valid & expanded_valid
            if deployment_metrics:
                if not bool(torch.isfinite(t).all()) or bool((t[..., 3:7].norm(dim=-1) == 0).any()):
                    raise ValueError('Invalid synthetic/real target quaternion or numeric pose')
            if first_invalid is None and not bool(valid.all()):
                bad = torch.nonzero(~valid)[0].tolist()
                window, tick, arm = bad
                episode, start = receipt.get('_selected_windows',plan['windows'][receipt['start']:receipt['stop']])[window]
                diagnostic = {'shard':ordinal,'window_index':receipt.get('_selected_global_indices',list(range(receipt['start'],receipt['stop'])))[window],
                    'episode':episode,'window_start':start,'tick':tick,'arm':arm,
                    'interpolation_storage_pred':p[window,tick,arm].tolist(),'initial':initial[window].tolist(),
                    'sparse':sparse[window].tolist()}
                print(json.dumps({'phase':'invalid_reconstruction','diagnostic':diagnostic}),flush=True)
                first_invalid = diagnostic
            p = p.masked_fill(~valid[...,None],float('nan'))
            errors['position_mm'].append((p[..., :3]-t[..., :3]).norm(dim=-1)*1000)
            if deployment_metrics:
                errors['rotation_deg'].append(2*torch.acos((F.normalize(p[..., 3:7].double(), dim=-1)*F.normalize(t[..., 3:7].double(), dim=-1)).sum(-1).abs().clamp(0, 1))*180/torch.pi)
            else:
                errors['rotation_deg'].append(2*torch.acos((F.normalize(p[..., 3:7], dim=-1)*F.normalize(t[..., 3:7], dim=-1)).sum(-1).abs().clamp(0, 1))*180/torch.pi)
            errors['tool_direction_deg'].append(torch.acos((quaternion_to_matrix(p[...,3:7])[...,0]*quaternion_to_matrix(t[...,3:7])[...,0]).sum(-1).clamp(-1,1))*180/torch.pi)
            errors['gripper_abs'].append((p[..., 7]-t[..., 7]).abs())
            errors['binary_correct'].append(((p[..., 7]>.5)==(t[..., 7]>.5)) & valid); errors['valid'].append(valid)
            if include_rule:
                if not deployment_metrics:
                    rule_sparse = codec.decode(images.to(device).flatten(0,1).float(),normalized=True).reshape(len(target),timing.num_keyframes,16).cpu()
                rule = timing.expand(rule_sparse,initial).reshape(-1,32,2,8)
                rule_errors['position_mm'].append((rule[...,:3]-t[...,:3]).norm(dim=-1)*1000)
                rq, tq = (rule[...,3:7].double(), t[...,3:7].double()) if deployment_metrics else (rule[...,3:7], t[...,3:7])
                rule_errors['rotation_deg'].append(2*torch.acos((F.normalize(rq,dim=-1)*F.normalize(tq,dim=-1)).sum(-1).abs().clamp(0,1))*180/torch.pi)
                rule_errors['tool_direction_deg'].append(torch.acos((quaternion_to_matrix(rule[...,3:7])[...,0]*quaternion_to_matrix(t[...,3:7])[...,0]).sum(-1).clamp(-1,1))*180/torch.pi)
                rule_errors['gripper_abs'].append((rule[...,7]-t[...,7]).abs())
            c = codec.project(target); edge = torch.minimum(c, c.new_tensor((codec.tile_width-1,codec.tile_height-1))-c).amin((-1,-2,-3))
            errors['edge'].append(edge < 3*codec.config.sigma_pixels)
            displacement = (t[..., :3]-initial.reshape(-1,2,8)[:,None,:,:3]).norm(dim=-1)*1000
            errors['moving'].append((displacement.amax(1)>5)[:,None].expand(-1,32,-1))
            residual = (centres-gt_centres.reshape_as(centres)).reshape(-1,2,3,3,2).cpu()*scale[:, :, None]
            axis_abs += residual.double().abs().sum((0,3)); axis_sq += residual.double().square().sum((0,3))
            axis_max = torch.maximum(axis_max, residual.double().abs().amax((0,3)))
            axis_count += residual.shape[0]*3
            if ordinal % 100 == 0:
                print(json.dumps({'phase':'full_reconstruction','shard':ordinal,'seconds':time.monotonic()-begun}),flush=True)
    errors = {k: torch.cat(v) for k,v in errors.items()}
    result = {'scope':'ALL training windows, in-sample frozen-VAE reconstruction; no unseen real generalization or policy quality claim',
              'num_windows':plan['window_count'],'command_occurrences':plan['command_occurrences'],
              'unique_source_commands':plan['unique_commands'],'invalid_arm_count':int((~errors['valid']).sum()),
              'invalid_arm_rate':float((~errors['valid']).float().mean()),'valid_arm_count':int(errors['valid'].sum()),'planned_arm_count':errors['valid'].numel(),
              'error_denominator':'finite valid arm poses only; invalids remain in planned_arm_count and invalid_arm_rate','first_invalid':first_invalid,
              'gripper_binary_accuracy':float(errors['binary_correct'].float().mean()),'seconds':time.monotonic()-begun}
    result.update({k:distribution(errors[k]) for k in ('position_mm','rotation_deg','gripper_abs')})
    result['tool_direction_deg']=distribution(errors['tool_direction_deg'])
    result['per_arm'] = {arm:{k:distribution(errors[k][...,i]) for k in ('position_mm','rotation_deg','gripper_abs')} for i,arm in enumerate(('left','right'))}
    result['subsets'] = {name:{'num_arm_poses':int(mask.sum()), **{k:distribution(errors[k][mask]) for k in ('position_mm','rotation_deg','gripper_abs')}}
        for name,mask in [('edge_within_3sigma',errors['edge']),('interior',~errors['edge']),('moving_arm_window_gt5mm',errors['moving']),('static_arm_window_le5mm',~errors['moving'])]}
    result['projection_marker_axis_error_mm'] = {'order':{'arms':['left','right'],'projections':[list(v) for v in codec.projections],'pixel_axes':['x','y']},
        'mae':(axis_abs/axis_count).tolist(),'rmse':(axis_sq/axis_count).sqrt().tolist(),'max':axis_max.tolist(),'points_per_axis':axis_count}
    result['codec']=codec.metadata()
    result['action_keyframe_stride']=timing.stride
    if include_rule:
        result['rule_same_pixels'] = {k:distribution(torch.cat(value)) for k,value in rule_errors.items()}
    worst = errors['position_mm'].flatten().nan_to_num(nan=-float('inf')).topk(min(20,int(errors['valid'].sum()))).indices
    result['largest_position_errors'] = []
    for index in worst.tolist():
        window,tick_arm=divmod(index,64);tick,arm=divmod(tick_arm,2);eid,start=evaluated_windows[window]
        result['largest_position_errors'].append({'episode':eid,'window_start':start,'command_frame':start+tick,'arm':arm,
            'position_mm':float(errors['position_mm'][window,tick,arm]),'rotation_deg':float(errors['rotation_deg'][window,tick,arm]),'gripper_abs':float(errors['gripper_abs'][window,tick,arm])})
    if deployment_metrics:
        errors['glyph_valid'] = torch.cat(glyph_masks)
        result['deployment'] = deployment_summary(errors)
    if window_indices is not None:
        result.update(scope='Fixed fitting-window probe; all selected windows remain in training',
                      window_indices=sorted(window_indices), num_windows=len(window_indices),
                      command_occurrences=len(window_indices)*32,
                      unique_source_commands=len({(e, start+t) for e, start in evaluated_windows for t in range(32)}))
    if groups is not None:
        result['grouped_metrics'] = grouped_metrics(errors, groups, plan['window_count'])
    return result


def grouped_metrics(errors, groups, window_count):
    """Summarize the existing per-window errors; no cache reads or predictions."""
    summaries = {}
    for name, indices in groups.items():
        if not indices or len(set(indices)) != len(indices):
            raise ValueError('Empty or duplicate evaluation group: ' + name)
        if any(not isinstance(i, int) or i < 0 or i >= window_count for i in indices):
            raise ValueError('Evaluation group index outside declared windows: ' + name)
        chosen = torch.tensor(indices, dtype=torch.long)
        valid = errors['valid'][chosen]
        summary = {
            'num_windows': len(indices),
            'planned_arm_count': valid.numel(),
            'valid_arm_count': int(valid.sum()),
            'invalid_arm_count': int((~valid).sum()),
            'invalid_arm_rate': float((~valid).float().mean()),
            'gripper_binary_accuracy': float(errors['binary_correct'][chosen].float().mean()),
            'error_denominator': 'finite valid arm poses; invalids remain in planned count',
        }
        for metric in ('position_mm', 'rotation_deg', 'tool_direction_deg', 'gripper_abs'):
            summary[metric] = distribution(errors[metric][chosen])
        summary['per_arm'] = {
            arm: {metric: distribution(errors[metric][chosen, :, i])
                  for metric in ('position_mm', 'rotation_deg', 'tool_direction_deg', 'gripper_abs')}
            for i, arm in enumerate(('left', 'right'))
        }
        if 'glyph_valid' in errors:
            subset = {key: value[chosen] for key, value in errors.items()}
            summary['deployment'] = deployment_summary(subset)
        summaries[name] = summary
    return summaries


def deployment_summary(errors):
    """Diagnostic shared mask plus all-command eligibility; own scores remain primary."""
    own = errors['valid']
    glyph = errors['glyph_valid']
    shared = own & glyph
    whole = shared.all(dim=(-1, -2))
    return {
        'schema': 'cnn-own-glyph-deployment-v1',
        'own_gripper_tolerance': [-0.0001, 1.0001],
        'source_render_valid_windows': own.shape[0],
        'source_render_provenance': 'Complete normal renderer/VAE cache; render failure aborts cache construction',
        'planned_windows': own.shape[0],
        'own_valid_windows': int(own.all(dim=(-1, -2)).sum()),
        'glyph_valid_windows': int(glyph.all(dim=(-1, -2)).sum()),
        'deployment_eligible_windows': int(whole.sum()),
        'deployment_rejected_windows': int((~whole).sum()),
        'planned_arm_count': own.numel(),
        'own_valid_arm_count': int(own.sum()),
        'glyph_valid_arm_count': int(glyph.sum()),
        'shared_valid_arm_count': int(shared.sum()),
        'planned_commands': own.shape[0] * own.shape[1],
        'own_valid_commands': int(own.all(dim=-1).sum()),
        'glyph_valid_commands': int(glyph.all(dim=-1).sum()),
        'shared_valid_commands': int(shared.all(dim=-1).sum()),
        'shared_pose_metrics': {metric: distribution(errors[metric][shared])
                                for metric in ('position_mm', 'rotation_deg', 'tool_direction_deg', 'gripper_abs')},
        'interpretation': 'Shared-arm errors are diagnostic; any invalid glyph rejects the whole deployment window',
    }


def calibration_shards(caches, mixed, seed, epoch):
    if mixed:
        from scripts.representation.cnn_mixture import schedule, iter_combined
        return iter_combined(caches, schedule([cache[2] for cache in caches], seed, epoch), iter_shards)
    root, plan, manifest, numeric = caches[0]
    return ((0, ordinal, receipt, images, plan, numeric)
            for ordinal, receipt, images in iter_shards(root, manifest, range(len(manifest['shards']))))


def payload(model, codec, config, steps):
    return {'model':model.state_dict(),'codec':codec.metadata(),'steps':steps,'training':config,
        'training_domain':{'horizon':32,'raw_frames':9,'latent_frames':3,'action_video_freq_ratio':4,'action_keyframe_stride':4//codec.pack_size,'pack_size':codec.pack_size}}


def reconstruction_stable(metrics, tolerance=.03):
    """Two small position changes, without a material rotation/gripper regression."""
    if len(metrics) < 3:
        return False
    for previous, current in zip(metrics[-3:-1], metrics[-2:]):
        previous, current = previous['reconstruction'], current['reconstruction']
        if previous.get('invalid_arm_count',0) or current.get('invalid_arm_count',0):
            return False
        for statistic in ('mean', 'p95'):
            old = previous['position_mm'][statistic]
            if abs(current['position_mm'][statistic] - old) > tolerance * max(old, 1e-12):
                return False
        rotation_metric = 'tool_direction_deg' if previous.get('codec', {}).get('marker_count') == 2 else 'rotation_deg'
        for metric in (rotation_metric, 'gripper_abs'):
            for statistic in ('mean', 'p95'):
                if current[metric][statistic] > previous[metric][statistic] * (1 + tolerance):
                    return False
    return True


def extend_completed_run(out, previous, config):
    """Preserve a completed phase, then continue its optimizer at an epoch boundary.

    Only the epoch limit, explicit stopping policy and the documented removal of
    normalized-pixel FP16 rounding may change. No optimizer or RNG is reset.
    """
    mutable = {'epochs', 'stop_when_stable', 'input_precision_phases'}
    if ({k:v for k,v in previous.items() if k not in mutable}
            != {k:v for k,v in config.items() if k not in mutable}
            or config['epochs'] <= previous['epochs']):
        raise ValueError('extension may only increase epochs with unchanged optimizer/data settings')
    result = json.loads((out/'metrics.json').read_text())
    state = torch.load(out/'train_state.pt', map_location='cpu', weights_only=False)
    count = len(result.get('epochs', []))
    if (result.get('status') != 'COMPLETE' or result['config'] != previous
            or state['config'] != previous or count == 0 or state['epoch'] != count
            or state['cursor'] != 0 or state['patches_seen_in_epoch'] != 0
            or state['steps'] != result['epochs'][-1]['steps']
            or json.loads(json.dumps(state['metrics'])) != result['epochs']
            or not all(k in state for k in ('model', 'optimizer', 'cpu_rng', 'cuda_rng'))):
        raise ValueError('extension requires a complete published epoch and matching optimizer/RNG state')
    config = dict(config)
    phases = list(previous.get('input_precision_phases', [{'first_epoch':1, 'normalized_pixel_dtype':'float16'}]))
    if phases[-1]['normalized_pixel_dtype'] != 'float32':
        phases.append({'first_epoch':count+1, 'normalized_pixel_dtype':'float32'})
    config['input_precision_phases'] = phases
    names = ('config.json', 'metrics.json', 'epoch_metrics.json', 'train_state.pt',
             'decoder.pt', 'decoder_before_bn.pt', 'decoder_bn_calibrated.pt')
    if any(not (out/name).is_file() or (out/name).is_symlink() for name in names):
        raise ValueError('completed phase files must be regular files')
    archive = out/'completed_phases'/f'epochs_{count:02d}'
    archive.mkdir(parents=True, exist_ok=False)
    for name in names:
        os.link(out/name, archive/name)
    publish_json(archive/'continuation.json', {'completed_epochs':count,
        'requested_total_epochs':config['epochs'], 'previous_config':previous,
        'new_config':config, 'preservation':'hardlinks; no weight copy, reset or source data change',
        'resume_steps':state['steps'], 'input_precision_phases':phases})
    state['config'] = config
    atomic_torch(out/'train_state.pt', state)
    publish_json(out/'config.json', config)
    return config


def train(args):
    if args.epochs<=0 or args.batch_size<=0 or args.lr<=0: raise ValueError('positive training budget required')
    mixed_ratio = getattr(args, 'sampler', 'legacy') == 'mixed-ratio'
    if not mixed_ratio and any(getattr(args, k, None) is not None for k in ('synthetic_real_ratio', 'lr_schedule', 'eval_batch_size')) or (not mixed_ratio and getattr(args, 'analysis_only', False)) or (not mixed_ratio and getattr(args, 'stop_after_epochs', None) is not None):
        raise ValueError('Sampler/schedule/scoring overrides require explicit mixed-ratio mode')
    if mixed_ratio:
        from scripts.representation.full_cnn_training import validate_options
        validate_options(args)
    root,plan,codec=read_plan(args.cache)
    manifest=json.loads((root/'manifest.json').read_text())
    if not manifest.get('complete') or manifest['plan_digest']!=plan_digest(plan):
        raise ValueError('CNN requires the finalized all-episode cache')
    parent_plan_digest=plan_digest(plan)
    selection_path=getattr(args,'selection',None)
    if selection_path:
        if args.initialize or args.spatial_initialize: raise ValueError('Selected CNN requires fresh architecture; parent weights forbidden')
        from uniwave.data.robotwin.robotwin_selection import select_pixel_view
        plan,manifest=select_pixel_view(plan,manifest,selection_path)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    config={'schema':'uniwave-all-command-cnn-training-v1','cache':str(root),'plan_digest':parent_plan_digest,
        'epochs':args.epochs,'stop_when_stable':args.stop_when_stable,'batch_size_patches':args.batch_size,'lr':args.lr,'optimizer':'AdamW','betas':[.9,.999],
        'weight_decay':1e-4,'clip_grad_norm':1,'seed':args.seed,'initialize':str(Path(args.initialize).resolve()) if args.initialize else None,
        'loss':'SmoothL1(pixel marker centres) + 5*MSE(gripper); no claim that pixel loss itself is physical EEF loss',
        'lr_schedule':'constant; preserve tested2e-4 without batch scaling','sampling':'shuffle shards then every patch once within each shard; no real holdout',
        'images':'actual frozen Wan VAE decoded RGB with deployment normalization','coverage':{k:plan[k] for k in ('window_count','unique_commands','command_occurrences','patch_count')}}
    if selection_path: config['selection']=plan['selection']
    caches=[(root,plan,manifest,None)];synthetic_cache=getattr(args,'synthetic_cache',None);diagnostic_cache=getattr(args,'synthetic_diagnostic_cache',None)
    if synthetic_cache:
        from scripts.representation.cnn_mixture import additional_cache
        extra=additional_cache(synthetic_cache,plan,split='train',expected_count=None if mixed_ratio else (plan['window_count']+3)//4)
        sr,sp,sm,sn,identity=extra;caches.append((sr,sp,sm,sn))
        config['synthetic_mixture']={'cache':str(sr),'plan_digest':plan_digest(sp),'identity':identity,'real_windows':plan['window_count'],'synthetic_windows':sp['window_count'],'real_patch_count':plan['patch_count'],'synthetic_patch_count':sp['patch_count'],'weighting':'equal per patch; every selected real and synthetic patch once per epoch'}
    diagnostic=None
    if diagnostic_cache:
        from scripts.representation.cnn_mixture import additional_cache
        diagnostic=additional_cache(diagnostic_cache,plan,split='diagnostic')
        if synthetic_cache and diagnostic[-1]['corpus_id']==identity['corpus_id']:raise ValueError('diagnostic corpus must be independent')
        config['synthetic_diagnostic']={'cache':str(diagnostic[0]),'plan_digest':plan_digest(diagnostic[1]),'identity':diagnostic[-1],'not_training_or_BN':True}

    if mixed_ratio:
        from scripts.representation.full_cnn_training import training_contract
        caches[0] = (root, plan, manifest, load_numerics(plan['source']))
        config.update(training_contract(args, caches))
        config['synthetic_mixture']['weighting'] = 'explicit synthetic/real frequency; independent continuous source cycles'

    if args.spatial_initialize:
        if args.initialize: raise ValueError('choose strict initialize or explicit spatial initialize')
        config['spatial_initialize']=str(Path(args.spatial_initialize).resolve())
    if args.initial_fp16_epochs:
        if not 0 < args.initial_fp16_epochs < args.epochs: raise ValueError('invalid precision phase')
        config['initial_fp16_epochs']=args.initial_fp16_epochs
    with (out/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'config.json').exists():
            previous=json.loads((out/'config.json').read_text())
            if not args.resume: raise ValueError('output exists; explicit --resume required')
            config['input_precision_phases']=previous.get('input_precision_phases', [{'first_epoch':1,'normalized_pixel_dtype':'float32'}])
            if args.extend_completed:
                config=extend_completed_run(out,previous,config)
            elif previous!=config:
                raise ValueError('resume requires exact config; completed runs may use --extend-completed')
        else:
            if args.resume or args.extend_completed: raise ValueError('cannot resume or extend a missing run')
            config['input_precision_phases']=([{'first_epoch':1,'normalized_pixel_dtype':'float16'},{'first_epoch':args.initial_fp16_epochs+1,'normalized_pixel_dtype':'float32'}] if args.initial_fp16_epochs else [{'first_epoch':1,'normalized_pixel_dtype':'float32'}])
            publish_json(out/'config.json',config)
        numeric=caches[0][3] if mixed_ratio else load_numerics(plan['source']);caches[0]=(root,plan,manifest,numeric);device='cuda';torch.manual_seed(args.seed)
        model=load_action_decoder(args.initialize,device=device,codec=codec) if args.initialize else ActionImageDecoder(codec).to(device)
        if args.spatial_initialize:
            # Explicit reuse of spatial network weights, never codec identity.
            initial=load_action_decoder(args.spatial_initialize,device='cpu')
            state=initial.state_dict()
            if getattr(codec,'marker_count',3)==2:
                state['head.2.weight']=state['head.2.weight'][:2].clone();state['head.2.bias']=state['head.2.bias'][:2].clone()
                state['grip_head.weight']=torch.zeros_like(state['grip_head.weight']);state['grip_head.bias']=torch.zeros_like(state['grip_head.bias'])
            model.load_state_dict(state,strict=True)
            del initial
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        epoch=cursor=steps=seen=0;metrics=[]
        if args.resume:
            state=torch.load(out/'train_state.pt',map_location=device,weights_only=False)
            if state['config']!=config:raise ValueError('resume config mismatch')
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
            epoch,cursor,steps,seen=state['epoch'],state['cursor'],state['steps'],state['patches_seen_in_epoch']
            metrics=state['metrics'];torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        if mixed_ratio:
            import sys
            from scripts.representation.full_cnn_training import run
            run(args, config, caches, diagnostic, model, opt, codec, device, out,
                sys.modules[__name__], state if args.resume else None)
            return
        def save_state(current_epoch,next_cursor,patches_seen):
            atomic_torch(out/'train_state.pt',{'model':model.state_dict(),'optimizer':opt.state_dict(),'config':config,
                'epoch':current_epoch,'cursor':next_cursor,'steps':steps,'patches_seen_in_epoch':patches_seen,'metrics':metrics,
                'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()})
        saved=time.monotonic();start=time.monotonic()
        history=(out/'training.jsonl').open('a',buffering=1)
        for ep in range(epoch,args.epochs):
            if synthetic_cache:
                from scripts.representation.cnn_mixture import schedule
                combined=schedule([c[2]for c in caches],args.seed,ep);shard_order=list(range(len(combined)))
            else:shard_order=torch.randperm(len(manifest['shards']),generator=torch.Generator().manual_seed(args.seed+ep)).tolist()
            shard_positions={ordinal:position for position,ordinal in enumerate(shard_order)}
            offset=cursor if ep==epoch else 0;count=seen if ep==epoch else 0
            model.train()
            if synthetic_cache:
                from scripts.representation.cnn_mixture import iter_combined
                stream=iter_combined(caches,combined[offset:],iter_shards)
            else:stream=((0,ordinal,receipt,images,plan,numeric)for ordinal,receipt,images in iter_shards(root,manifest,shard_order[offset:]))
            source_counts={str(i):0 for i in range(len(caches))}
            if synthetic_cache:
                from scripts.representation.cnn_mixture import completed_prefix_counts
                source_counts=completed_prefix_counts(caches,combined[:offset],codec.pack_size)
            else:source_counts['0']=count
            source_loss={str(i):{'weighted_sum':0.,'patches':0}for i in range(len(caches))}
            for position,(source,ordinal,receipt,images,source_plan,source_numeric) in enumerate(stream,start=offset):
                if selection_path and not synthetic_cache: position=shard_positions[ordinal]
                target,_=labels(source_plan,receipt,source_numeric);patches,centres,grip=patch_data(codec,images,target,device)
                if ep < args.initial_fp16_epochs: patches=patches.half().float()
                order=torch.randperm(len(patches),device=device,generator=torch.Generator(device=device).manual_seed(args.seed+ep*100000+ordinal+source*100000000))
                for ids in order.split(args.batch_size):
                    p,g=model.predict_patches(patches[ids].float());centre_loss=F.smooth_l1_loss(p,centres[ids]);grip_loss=F.mse_loss(g,grip[ids]);loss=centre_loss+5*grip_loss
                    if not bool(torch.isfinite(loss)):raise ValueError('nonfinite CNN loss')
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    steps+=1;count+=len(ids);source_counts[str(source)]+=len(ids);source_loss[str(source)]['weighted_sum']+=loss.detach()*len(ids);source_loss[str(source)]['patches']+=len(ids)
                    if steps%500==0 or steps==1:
                        row={'epoch':ep+1,'step':steps,'patches_seen_in_epoch':count,'loss':float(loss.detach()),
                            'source_kind':'synthetic'if source else'real','marker_loss':float(centre_loss.detach()),'gripper_mse':float(grip_loss.detach()),'lr':opt.param_groups[0]['lr'],'seconds':time.monotonic()-start}
                        history.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
                del patches,centres,grip,images
                if time.monotonic()-saved>=args.save_seconds:
                    save_state(ep,position+1,count);saved=time.monotonic()
            expected_count=sum(c[1]['patch_count']for c in caches)
            if count!=expected_count or any(source_counts[str(i)]!=c[1]['patch_count']for i,c in enumerate(caches)):raise ValueError('epoch did not visit every real/synthetic patch exactly once')
            save_state(ep,len(shard_order),count)
            score=evaluate(model,root,plan,manifest,numeric,codec,device,deployment_metrics=bool(synthetic_cache))
            if synthetic_cache:
                from scripts.representation.cnn_mixture import synthetic_report
                extra_score=synthetic_report(model,caches[1],codec,device,evaluate)
            else:extra_score=None
            source_loss={k:{'weighted_sum':float(v['weighted_sum']),'patches':v['patches']}for k,v in source_loss.items()}
            epoch_metric={'epoch':ep+1,'steps':steps,'patches_visited':count,'minimum_visits_per_patch':1,'reconstruction':score}
            if synthetic_cache:epoch_metric.update(synthetic_reconstruction=extra_score,source_patch_counts=source_counts,source_loss_current_attempt=source_loss)
            metrics.append(epoch_metric)
            publish_json(out/'epoch_metrics.json',metrics)
            atomic_torch(out/f'epoch_{ep+1:02d}.pt',payload(model,codec,config,steps))
            save_state(ep+1,0,0);cursor=0;seen=0
            if args.stop_when_stable and reconstruction_stable(metrics):
                break
        history.close()
        before=metrics[-1]['reconstruction'];atomic_torch(out/'decoder_before_bn.pt',payload(model,codec,config,steps))
        model.train();bn=[m for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d)];momentum=[m.momentum for m in bn]
        for module in bn:module.reset_running_stats();module.momentum=None
        with torch.no_grad():
            from scripts.representation.cnn_mixture import iter_combined
            calibration_stream=calibration_shards(caches, bool(synthetic_cache), args.seed, len(metrics))
            for source,ordinal,receipt,images,source_plan,source_numeric in calibration_stream:
                target,_=labels(source_plan,receipt,source_numeric);patches,_,_=patch_data(codec,images,target,device)
                ids=torch.randperm(len(patches),device=device,generator=torch.Generator(device=device).manual_seed(args.seed+ordinal+source*100000000))
                for chunk in ids.split(args.batch_size):model.predict_patches(patches[chunk].float())
        for module,value in zip(bn,momentum):module.momentum=value
        after=evaluate(model,root,plan,manifest,numeric,codec,device,include_rule=True,deployment_metrics=bool(synthetic_cache))
        atomic_torch(out/'decoder_bn_calibrated.pt',payload(model,codec,config,steps))
        # Conservative fit-set rule: use recalibration only if no mean worsens.
        beneficial=after.get('invalid_arm_count',0)==0 and (before.get('invalid_arm_count',0)>0 or all(after[k]['mean']<=before[k]['mean'] for k in ('position_mm',('tool_direction_deg' if getattr(codec,'marker_count',3)==2 else 'rotation_deg'),'gripper_abs')))
        if (after if beneficial else before).get('invalid_arm_count',0):
            raise ValueError('Final decoder still has invalid reconstruction; weights/state preserved, decoder publication refused')
        selected=out/('decoder_bn_calibrated.pt' if beneficial else 'decoder_before_bn.pt')
        saved_payload=torch.load(selected,map_location='cpu',weights_only=False);atomic_torch(out/'decoder.pt',saved_payload)
        model=load_action_decoder(out/'decoder.pt',device=device,codec=codec)
        if synthetic_cache:
            from scripts.representation.cnn_mixture import synthetic_report
            publish_json(out/'synthetic_training_reconstruction.json',synthetic_report(model,caches[1],codec,device,evaluate))
        if diagnostic:
            dr,dp,dm,dn,_=diagnostic
            from scripts.representation.cnn_mixture import synthetic_report
            publish_json(out/'synthetic_diagnostic_reconstruction.json',synthetic_report(model,(dr,dp,dm,dn),codec,device,evaluate))
        exact_reload=all(torch.equal(v.detach().cpu(),saved_payload['model'][k].cpu()) for k,v in model.state_dict().items())
        if not exact_reload:raise ValueError('saved CNN weights changed on reload')
        if selection_path:
            _,receipt,images=next(iter_shards(root,manifest,range(len(manifest['shards']))))
            image=images[:1].flatten(0,1).to(device).float()
        else:
            receipt=manifest['shards'][0];image=read_images(root,receipt)[:1].flatten(0,1).to(device).float()
        with torch.no_grad():
            timing=ActionTiming(32,plan.get('action_keyframe_stride',1));initial=labels(plan,receipt,numeric)[1][:1]
            dimension=getattr(codec,'action_dimension',16)
            def expand(value): return timing.expand(value,initial) if dimension==16 else value
            fp32=expand(model(image).reshape(1,timing.num_keyframes,dimension).cpu());model.to(torch.bfloat16)
            bf16=expand(model(image).reshape(1,timing.num_keyframes,dimension).cpu());rule=expand(codec.decode(image,normalized=True).reshape(1,timing.num_keyframes,dimension).cpu())
        from uniwave.representation.action_codec import action_metrics
        precision={'scope':'first saved all-command window, same VAE float pixels','fp32_vs_bf16':action_metrics(bf16,fp32),
                   'rule_vs_saved_cnn':action_metrics(rule,fp32),'saved_checkpoint':str(out/'decoder.pt'),'all_saved_state_tensors_exact':exact_reload}
        if not bool(torch.isfinite(bf16).all()):raise ValueError('BF16 deployment decoder nonfinite')
        publish_json(out/'metrics.json',{'status':'COMPLETE','actual_epochs':len(metrics),
            'stop_reason':'two consecutive stable comparisons' if args.stop_when_stable and reconstruction_stable(metrics) else 'epoch budget',
            'stability_rule':('position mean/P95 <3% change; tool-direction/binary disagreement mean/P95 may not worsen >3%' if dimension==14 else 'position mean and P95 change <3% in two consecutive comparisons; rotation/gripper mean and P95 may not worsen >3%'),
            'config':config,'epochs':metrics,'bn_before':before,'bn_after':after,
            'bn_selected':beneficial,'selection':'BN calibration selected only if all three physical mean errors do not worsen; otherwise original running statistics',
            'selected_source':str(selected),'precision':precision,'total_seconds':time.monotonic()-start,
            'scope':'all data used for fitting; no unseen generalization validation; generated-policy domain adaptation remains a separate auxiliary training task'})
        print(json.dumps({'status':'COMPLETE','decoder':str(out/'decoder.pt'),'bn_selected':beneficial}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True);p.add_argument('--output',required=True)
    p.add_argument('--selection',help='Explicit episode selection bound to immutable parent source; fresh CNN only')
    p.add_argument('--spatial-initialize',help='explicit same spatial weights under a new codec; stored codec remains the active geometry')
    p.add_argument('--initial-fp16-epochs',type=int,default=0,help='match archived first-phase pixel rounding; default original float32 path')
    p.add_argument('--initialize');p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--synthetic-cache');p.add_argument('--synthetic-diagnostic-cache')
    p.add_argument('--sampler', choices=['legacy', 'mixed-ratio'], default='legacy')
    p.add_argument('--synthetic-real-ratio', help='Explicit synthetic/real exposure ratio for mixed-ratio')
    p.add_argument('--lr-schedule', choices=['constant', 'cosine'], default=None)
    p.add_argument('--eval-batch-size', type=int, default=None)
    p.add_argument('--probe-seed', type=int, default=None)
    p.add_argument('--stop-after-epochs', type=int, help='Operational mixed-ratio boundary stop; full scheduler/config budget unchanged')
    p.add_argument('--analysis-only', action='store_true', help='Required for zero-synthetic ablation; not a formal decoder recipe')
    p.add_argument('--lr',type=float,default=2e-4);p.add_argument('--seed',type=int,default=20261003)
    p.add_argument('--save-seconds',type=float,default=600);p.add_argument('--resume',action='store_true')
    p.add_argument('--extend-completed',action='store_true',help='preserve a completed phase and resume its full optimizer with a larger epoch limit')
    p.add_argument('--stop-when-stable',action='store_true',help='stop after two <3%% position changes without material rotation/gripper regression')
    args=p.parse_args();torch.set_num_threads(4)
    train(args)


if __name__=='__main__':main()
