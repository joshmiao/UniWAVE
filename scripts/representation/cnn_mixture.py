"""One optional additional cache; deterministic combined completed-shard cursor."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

import json, math, torch
from scripts.representation.prepare_action_decoder import read_plan, plan_digest, load_numerics
from scripts.representation.cnn_source_provider import binding

def additional_cache(path, real_plan, *, split, expected_count=None):
    root, plan, codec = read_plan(path)
    manifest = json.loads((root / 'manifest.json').read_text())
    if plan.get('source_kind') != 'synthetic' or not manifest.get('complete') or manifest['plan_digest'] != plan_digest(plan):
        raise ValueError('finalized explicit synthetic cache required')
    r = binding(plan['source'])
    if r['identity']['split'] != split or plan['codec'] != real_plan['codec'] or plan['vae'] != real_plan['vae']:
        raise ValueError('synthetic split/codec/VAE differs')
    if expected_count is not None and plan['window_count'] != expected_count:
        raise ValueError('synthetic count must add ceil(real windows/4)')
    return (root, plan, manifest, load_numerics(plan['source']), r['identity'])

def schedule(manifests, seed, epoch):
    keys = [(source, i) for source, m in enumerate(manifests) for i in sorted(m.get('_selected_shard_ordinals', range(len(m['shards']))))]
    order = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    return [keys[i] for i in order]

def visit_counts(plans):
    return {str(i): p['patch_count'] for i, p in enumerate(plans)}

def iter_combined(caches, order, reader):
    """One next-shard future across sources; at most current plus next resident."""
    from concurrent.futures import ThreadPoolExecutor

    def read_one(key):
        source, ordinal = key
        root, plan, manifest, numeric = caches[source]
        # The normal reader owns receipt, selection and immutable-file validation.
        rows = list(reader(root, manifest, [ordinal]))
        if len(rows) != 1 or rows[0][0] != ordinal:
            raise ValueError('Combined shard reader must return the exact requested shard')
        _, receipt, images = rows[0]
        return source, ordinal, receipt, images, plan, numeric

    keys = iter(order)
    first = next(keys, None)
    if first is None:
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(read_one, first)
        while future is not None:
            current = future.result()
            following = next(keys, None)
            future = executor.submit(read_one, following) if following is not None else None
            yield current
            # Release the current shard before waiting for its successor.
            del current


def completed_prefix_counts(caches, order, pack_size):
    counts = {str(i): 0 for i in range(len(caches))}
    for source, ordinal in order:
        _, plan, manifest, _ = caches[source]
        receipt = manifest['shards'][ordinal]
        n = receipt['stop'] - receipt['start']
        if '_selection_ids' in manifest:
            ids = set(manifest['_selection_ids'])
            n = sum((e in ids for e, _ in manifest['_parent_windows'][receipt['start']:receipt['stop']]))
        counts[str(source)] += n * 48 * pack_size
    return counts

def synthetic_report(model, cache, codec, device, evaluator):
    root, plan, manifest, numeric = cache
    metadata = numeric.rows
    groups = {}
    for i, row in enumerate(metadata):
        distance = row['actual_min_clearance_pixels'] / codec.config.sigma_pixels
        clearance = 'zero_numerical_guard' if distance < 0.001 else '0_to_0.5sigma' if distance < 0.5 else '0.5_to_1sigma' if distance < 1 else '1_to_2sigma' if distance < 2 else '2_to_3sigma' if distance < 3 else 'ge_3sigma'
        names = ['category:' + row['category'], 'actual_clearance:' + clearance, 'gripper:' + row['gripper_mode'], 'orientation:' + ('static' if all((a['static_orientation'] for a in row['arms'])) else 'slerp'), 'position:' + ('static' if all((a['static_position'] for a in row['arms'])) else 'moving')]
        for arm in row['arms']:
            if arm['boundary']:
                names.append('boundary_arm:' + str(arm['arm']))
        for name in names:
            groups.setdefault(name, []).append(i)
    aggregate = evaluator(model, root, plan, manifest, numeric, codec, device, include_rule=True, groups=groups, deployment_metrics=True)
    aggregate['scope'] = 'Explicit synthetic ' + numeric.config['identity']['split'] + ' inversion only'
    strata = aggregate.pop('grouped_metrics')
    return {'scope': 'Synthetic inversion only; separate from real fitting and native policy outcomes', 'source_identity': numeric.config['identity'], 'coverage': {name: len(ids) for name, ids in groups.items()}, 'all': aggregate, 'strata': strata, 'evaluation_passes': 1}
