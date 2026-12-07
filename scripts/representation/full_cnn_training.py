"""Opt-in full real epochs with independent synthetic exposure and exact resume."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

from fractions import Fraction
import math
import time
import json
import random

import torch
import torch.nn.functional as F


def ratio(value):
    try:
        result = Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise ValueError('Explicit finite nonnegative synthetic/real ratio required') from error
    if result < 0:
        raise ValueError('Synthetic/real ratio must be nonnegative')
    return result


def validate_options(args):
    frequency = ratio(args.synthetic_real_ratio)
    if type(args.probe_seed) is not int or args.probe_seed < 0:
        raise ValueError('Explicit nonnegative probe seed required')
    if frequency == 0 and not getattr(args, 'analysis_only', False):
        raise ValueError('Zero-synthetic is an explicitly analysis-only ablation')
    if not args.synthetic_cache:
        raise ValueError('Mixed-ratio requires an explicit immutable synthetic fit cache')
    if args.batch_size != 512 or args.lr != 1e-4 or args.lr_schedule != 'cosine':
        raise ValueError('Mixed-ratio recipe requires batch512, LR1e-4 and cosine explicitly')
    if args.eval_batch_size != 1024:
        raise ValueError('Mixed-ratio requires declared scoring batch1024')
    if args.initialize or args.spatial_initialize or args.initial_fp16_epochs:
        raise ValueError('Mixed-ratio requires fresh FP32 initialization')
    stop = getattr(args, 'stop_after_epochs', None)
    if stop is not None and (type(stop) is not int or not 0 < stop <= args.epochs):
        raise ValueError('Operational epoch stop must remain within declared full budget')
    if args.extend_completed or args.stop_when_stable:
        raise ValueError('Mixed-ratio completes its declared full real epoch budget')


def select_probe(cache, count, seed, *, synthetic=False):
    """Deterministic round-robin strata; these windows stay in the fitting corpus."""
    _, plan, manifest, numeric = cache
    allowed_episodes = set(manifest.get('_selection_ids', [e for e, _ in plan['windows']]))
    buckets = {}
    for index, (episode, _) in enumerate(plan['windows']):
        if episode not in allowed_episodes:
            continue
        if synthetic:
            row_index = numeric.ids[episode] if hasattr(numeric, 'ids') else episode
            key = numeric.rows[row_index]['category']
        else:
            metadata = getattr(numeric, 'metadata', None)
            key = (metadata if metadata is not None else numeric)[episode]['task']
        buckets.setdefault(str(key), []).append(index)
    rng = random.Random(seed)
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
    selected = []
    available = sum(len(values) for values in buckets.values())
    target = min(count, available)
    while len(selected) < target:
        for key in sorted(buckets):
            if buckets[key] and len(selected) < target:
                selected.append(buckets[key].pop())
    if not selected:
        raise ValueError('Empty declared fitting probe population')
    return sorted(selected)


def training_contract(args, caches):
    frequency = ratio(args.synthetic_real_ratio)
    real = caches[0][1]['patch_count'] * args.epochs
    synthetic = math.ceil(real * frequency)
    return {
        'training_mode': 'independent-source-mixed-ratio-v1',
        'synthetic_real_ratio': str(frequency),
        'analysis_only': bool(getattr(args, 'analysis_only', False)),
        'source_exposure_budgets': [real, synthetic],
        'real_patches_per_epoch': caches[0][1]['patch_count'],
        'synthetic_pool_patches': caches[1][1]['patch_count'],
        'planned_optimizer_updates': sum(math.ceil((boundary((ep+1)*caches[0][1]['patch_count'], [real, synthetic]) - boundary(ep*caches[0][1]['patch_count'], [real, synthetic])) / args.batch_size) for ep in range(args.epochs)),
        'lr_schedule': 'cosine over complete declared real+synthetic exposure',
        'sampling': 'every real patch once per real epoch; synthetic independent continuous cycles',
        'normalized_pixel_dtype': 'float32',
        'batch_norm': 'training running statistics; no post-training recalibration',
        'eval_batch_size': args.eval_batch_size,
        'epoch_probe': {'seed': args.probe_seed,
                        'real_window_indices': select_probe(caches[0], 256, args.probe_seed),
                        'synthetic_window_indices': select_probe(caches[1], 64, args.probe_seed, synthetic=True),
                        'scope': 'fixed task/category-stratified fitting probe; remains in training; diagnostic excluded'},
        'prefetch': 'one validated next CPU shard per source; at most current+next per source',
    }


def boundary(real_seen, budgets):
    return (real_seen * sum(budgets) + budgets[0] - 1) // budgets[0]


def verify_resume(state, config):
    required = {'mixed_sampler', 'scheduler', 'model', 'optimizer', 'cpu_rng', 'cuda_rng'}
    if not required <= state.keys() or state['config'] != config:
        raise ValueError('Mixed-ratio cannot resume a legacy or differently bound training state')
    sampler = state['mixed_sampler']
    scheduler = state['scheduler']
    if (sampler['identity']['source_exposure_budgets'] != config['source_exposure_budgets']
            or scheduler['schedule'] != 'cosine'
            or scheduler['exposure_budget'] != sum(config['source_exposure_budgets'])
            or scheduler['seen'] != sum(sampler['seen'])
            or state['steps'] != sampler['batch_number']
            or state['cursor'] != sampler['batch_number']
            or state['epoch'] != len(state['metrics'])):
        raise ValueError('Mixed-ratio sampler/optimizer/scheduler/epoch state differs')
    real_seen = sampler['seen'][0]
    epoch_size = config['real_patches_per_epoch']
    if not state['epoch'] * epoch_size <= real_seen <= (state['epoch'] + 1) * epoch_size:
        raise ValueError('Mixed-ratio real epoch cursor differs')


def run(args, config, caches, diagnostic, model, optimizer, codec, device, out, normal, state):
    from scripts.representation.ratio_pixels import RatioPixels
    from scripts.representation.mixed_batches import learning_rate
    if state is not None:
        verify_resume(state, config)
    budgets = config['source_exposure_budgets']
    stream = RatioPixels(caches, normal, codec, device, args.batch_size, args.seed,
                         budgets, None if state is None else state['mixed_sampler'])
    metrics = [] if state is None else list(state['metrics'])
    steps = 0 if state is None else state['steps']
    begun = time.monotonic()
    saved = begun
    history = (out / 'training.jsonl').open('a', buffering=1)

    def save(epoch, epoch_seen):
        normal.atomic_torch(out / 'train_state.pt', {
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': config,
            'epoch': epoch, 'cursor': stream.sampler.batch_number, 'steps': steps,
            'patches_seen_in_epoch': epoch_seen, 'metrics': metrics,
            'mixed_sampler': stream.sampler.state_dict(),
            'scheduler': {'schedule': 'cosine', 'seen': sum(stream.sampler.seen),
                          'exposure_budget': sum(budgets), 'last_lr': optimizer.param_groups[0]['lr']},
            'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
        })

    def evaluate(cache, **kwargs):
        root, plan, manifest, numeric = cache
        return normal.evaluate(model, root, plan, manifest, numeric, codec, device,
                               eval_batch_size=args.eval_batch_size, deployment_metrics=True, **kwargs)

    try:
        for epoch in range(len(metrics), args.epochs):
            end_real = (epoch + 1) * config['real_patches_per_epoch']
            end_total = boundary(end_real, budgets)
            start_total = boundary(epoch * config['real_patches_per_epoch'], budgets)
            model.train()
            while sum(stream.sampler.seen) < end_total:
                previous = sum(stream.sampler.seen)
                batch = stream.next_batch(maximum=end_total - previous)
                if batch is None:
                    raise ValueError('Mixed sampler ended before the complete real epoch')
                patches, centres, grip, source_ids, _ = batch
                lr = learning_rate(args.lr, 'cosine', previous, sum(budgets))
                for group in optimizer.param_groups:
                    group['lr'] = lr
                prediction, gripper = model.predict_patches(patches.float())
                marker_loss = F.smooth_l1_loss(prediction, centres)
                gripper_loss = F.mse_loss(gripper, grip)
                loss = marker_loss + 5 * gripper_loss
                if not bool(torch.isfinite(loss)):
                    raise ValueError('Nonfinite mixed CNN loss; no successful state published')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                if steps == 1 or steps % 500 == 0:
                    row = {'epoch': epoch + 1, 'step': steps, 'loss': float(loss.detach()),
                           'marker_loss': float(marker_loss.detach()), 'gripper_mse': float(gripper_loss.detach()),
                           'source_patch_counts_total': list(stream.sampler.seen), 'lr': lr,
                           'seconds': time.monotonic() - begun}
                    history.write(json.dumps(row) + '\n')
                    print(json.dumps(row), flush=True)
                if time.monotonic() - saved >= args.save_seconds:
                    save(epoch, sum(stream.sampler.seen) - start_total)
                    saved = time.monotonic()
            if stream.sampler.seen[0] != end_real:
                raise ValueError('Mixed epoch did not cover each real patch exactly once')
            # Preserve updated weights/state before evaluation, including evaluation failures.
            normal.atomic_torch(out / f'epoch_{epoch+1:02d}.pt', normal.payload(model, codec, config, steps))
            save(epoch, end_total - start_total)
            real_score = evaluate(caches[0], window_indices=config['epoch_probe']['real_window_indices'])
            synthetic_score = evaluate(caches[1], window_indices=config['epoch_probe']['synthetic_window_indices'])
            metric = {'epoch': epoch + 1, 'steps': steps, 'patches_visited': end_total - start_total,
                      'minimum_real_visits_per_patch': 1, 'reconstruction': real_score,
                      'synthetic_reconstruction': synthetic_score,
                      'source_patch_counts_total': list(stream.sampler.seen)}
            metrics.append(metric)
            normal.publish_json(out / 'epoch_metrics.json', metrics)
            save(epoch + 1, 0)
            if getattr(args, 'stop_after_epochs', None) == epoch + 1 and epoch + 1 < args.epochs:
                print(json.dumps({'status': 'STOPPED_AT_COMPLETE_REAL_EPOCH', 'completed_epochs': epoch + 1,
                                  'planned_epochs': args.epochs, 'steps': steps}), flush=True)
                return
        if stream.sampler.seen != budgets:
            raise ValueError('Declared source exposure budget not complete')
    finally:
        stream.close()
        history.close()


    score = evaluate(caches[0], include_rule=True)
    if score.get('invalid_arm_count', 0):
        raise ValueError('Final mixed CNN has invalid own reconstruction; publication refused')
    final = normal.payload(model, codec, config, steps)
    normal.atomic_torch(out / 'decoder_before_bn.pt', final)
    normal.atomic_torch(out / 'decoder.pt', final)
    reloaded = normal.load_action_decoder(out / 'decoder.pt', device=device, codec=codec)
    if not all(torch.equal(value.detach().cpu(), final['model'][key].cpu())
               for key, value in reloaded.state_dict().items()):
        raise ValueError('Mixed CNN saved state changed on strict reload')
    model = reloaded
    from scripts.representation.cnn_mixture import synthetic_report
    scorer = lambda *a, **kw: normal.evaluate(*a, eval_batch_size=args.eval_batch_size, **kw)
    normal.publish_json(out / 'synthetic_training_reconstruction.json',
                        synthetic_report(model, caches[1], codec, device, scorer))
    if diagnostic:
        normal.publish_json(out / 'synthetic_diagnostic_reconstruction.json',
                            synthetic_report(model, diagnostic[:4], codec, device, scorer))
    root, plan, manifest, numeric = caches[0]
    _, receipt, images = next(normal.iter_shards(root, manifest, range(len(manifest['shards']))))
    image = images[:1].flatten(0, 1).to(device).float()
    from uniwave.representation.action_timing import ActionTiming
    from uniwave.representation.action_codec import action_metrics
    timing = ActionTiming(32, plan.get('action_keyframe_stride', 1))
    initial = normal.labels(plan, receipt, numeric)[1][:1]
    with torch.no_grad():
        fp32 = timing.expand(model(image).reshape(1, timing.num_keyframes, 16).cpu(), initial)
        model.to(torch.bfloat16)
        bf16 = timing.expand(model(image).reshape(1, timing.num_keyframes, 16).cpu(), initial)
        rule = timing.expand(codec.decode(image, normalized=True).reshape(1, timing.num_keyframes, 16).cpu(), initial)
    if not bool(torch.isfinite(bf16).all()):
        raise ValueError('BF16 deployment decoder nonfinite')
    precision = {'scope': 'first selected real window, same VAE float pixels',
                 'fp32_vs_bf16': action_metrics(bf16, fp32),
                 'rule_vs_saved_cnn': action_metrics(rule, fp32),
                 'saved_checkpoint': str(out / 'decoder.pt'),
                 'all_saved_state_tensors_exact': True}
    normal.publish_json(out / 'metrics.json', {
        'status': 'COMPLETE', 'actual_epochs': len(metrics), 'stop_reason': 'complete real epoch budget',
        'config': config, 'epochs': metrics, 'epoch_metrics_scope': 'fixed fitting probes only',
        'full_reconstruction': score, 'bn_before': score, 'bn_after': score, 'bn_selected': False,
        'selection': 'declared final epoch; original training BN preserved',
        'selected_source': str(out / 'decoder.pt'),
        'precision': precision,
        'total_seconds': time.monotonic() - begun,
        'scope': 'all declared fitting real epochs; independent synthetic fit exposure; diagnostic never optimized',
    })
    print(json.dumps({'status': 'COMPLETE', 'decoder': str(out / 'decoder.pt')}), flush=True)
