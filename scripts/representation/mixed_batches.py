"""Deterministic mixed patch batches and a bounded two-source pixel buffer."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor

import torch


class PatchSampler:
    """Every source patch once per cycle, with exact rational prefix quotas."""

    def __init__(self, counts, batch_size, seed, epoch=0, state=None, mode='mixed'):
        self.counts = [list(map(int, source)) for source in counts]
        assert len(self.counts) == 2 and all(all(n > 0 for n in c) for c in self.counts)
        self.totals = [sum(c) for c in self.counts]
        assert min(self.totals) > 0 and batch_size > 0
        self.batch_size, self.seed, self.epoch = int(batch_size), int(seed), int(epoch)
        assert mode in ('mixed', 'shard')
        self.mode = mode
        pairs = [(source, ordinal) for source, c in enumerate(self.counts)
                 for ordinal in range(len(c))]
        permutation = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        self.combined = [pairs[i] for i in permutation]
        self.orders = [[ordinal for source, ordinal in self.combined if source == s]
                       for s in range(2)]
        self.cursor = [[0, 0], [0, 0]]
        self.seen = [0, 0]
        self.batch_number = 0
        self._permutations = {}
        self.identity = {'counts_sha256': hashlib.sha256(json.dumps(self.counts).encode()).hexdigest(),
                         'batch_size': self.batch_size, 'seed': self.seed, 'epoch': self.epoch,
                         'mode': mode,
                         'algorithm': 'combined-shard-order-per-source-patch-permutation-rational-prefix-v2'}
        if state is not None:
            assert state['identity'] == self.identity
            self.cursor = [list(x) for x in state['cursor']]
            self.seen = list(state['seen'])
            self.batch_number = state['batch_number']
            for source in range(2):
                shard_cursor, patch_cursor = self.cursor[source]
                prefix = sum(self.counts[source][o] for o in self.orders[source][:shard_cursor])
                assert prefix + patch_cursor == self.seen[source]
                assert 0 <= self.seen[source] <= self.totals[source]
                if shard_cursor == len(self.orders[source]):
                    assert patch_cursor == 0
                else:
                    assert 0 <= patch_cursor < self.counts[source][self.orders[source][shard_cursor]]

    def state_dict(self):
        return {'identity': self.identity.copy(), 'cursor': [list(c) for c in self.cursor],
                'seen': list(self.seen), 'batch_number': self.batch_number}

    def _take(self, source, amount):
        segments = []
        while amount:
            position, offset = self.cursor[source]
            ordinal = self.orders[source][position]
            key = (source, ordinal)
            if key not in self._permutations:
                self._permutations[key] = torch.randperm(self.counts[source][ordinal],
                    generator=torch.Generator().manual_seed(
                        self.seed + self.epoch * 100000 + ordinal + source * 100000000))
            order = self._permutations[key]
            take = min(amount, len(order) - offset)
            segments.append((source, ordinal, order[offset:offset + take]))
            offset += take
            self.seen[source] += take
            amount -= take
            if offset == len(order):
                self.cursor[source] = [position + 1, 0]
                del self._permutations[key]
            else:
                self.cursor[source] = [position, offset]
        return segments

    def next_batch(self, maximum=None):
        remaining = sum(self.totals) - sum(self.seen)
        if remaining == 0:
            return None
        amount = min(self.batch_size, remaining, maximum if maximum is not None else remaining)
        assert amount > 0
        if self.mode == 'shard':
            source, ordinal = self.combined[self.cursor[0][0] + self.cursor[1][0]]
            position, offset = self.cursor[source]
            assert self.orders[source][position] == ordinal
            amount = min(amount, self.counts[source][ordinal] - offset)
            self.batch_number += 1
            return self._take(source, amount)
        prefix = sum(self.seen) + amount
        target_real = prefix * self.totals[0] // sum(self.totals)
        real = target_real - self.seen[0]
        synthetic = amount - real
        assert 0 <= real <= self.totals[0] - self.seen[0]
        assert 0 <= synthetic <= self.totals[1] - self.seen[1]
        result = self._take(0, real) + self._take(1, synthetic)
        self.batch_number += 1
        return result


def learning_rate(base_lr, schedule, seen, exposure_budget):
    assert base_lr > 0 and exposure_budget > 0 and 0 <= seen <= exposure_budget
    if schedule == 'constant':
        return base_lr
    if schedule == 'cosine':
        return base_lr * .5 * (1 + math.cos(math.pi * seen / exposure_budget))
    raise ValueError('explicit constant or cosine schedule required')


class MixedPixels:
    """Normal cache checks; at most one current GPU patch shard per source."""

    def __init__(self, caches, normal, codec, device, batch_size, seed, epoch=0, state=None):
        self.caches, self.normal, self.codec, self.device = caches, normal, codec, device
        self.ordinals, counts = [], []
        for root, plan, manifest, numeric in caches:
            ordinals = list(manifest.get('_selected_shard_ordinals', range(len(manifest['shards']))))
            source_counts = []
            for ordinal in ordinals:
                receipt = manifest['shards'][ordinal]
                windows = receipt['stop'] - receipt['start']
                if '_selection_ids' in manifest:
                    selected = set(manifest['_selection_ids'])
                    windows = sum(e in selected for e, _ in manifest['_parent_windows'][receipt['start']:receipt['stop']])
                source_counts.append(windows * 48 * codec.pack_size)
            self.ordinals.append(ordinals)
            counts.append(source_counts)
        assert [sum(c) for c in counts] == [c[1]['patch_count'] for c in caches]
        self.sampler = PatchSampler(counts, batch_size, seed, epoch, state)
        self.buffers = {}
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.pending = {}
        self.order_positions = [{o: i for i, o in enumerate(order)} for order in self.sampler.orders]

    def _read(self, source, local_ordinal):
        root, plan, manifest, numeric = self.caches[source]
        ordinal = self.ordinals[source][local_ordinal]
        return self.normal.read_images(root, manifest['shards'][ordinal])

    def _load(self, source, local_ordinal):
        pending = self.pending.pop(source, None)
        if pending is not None:
            wanted, future = pending
            assert wanted == local_ordinal, 'Prefetch must follow deterministic source order'
            images = future.result()
        else:
            images = self._read(source, local_ordinal)
        position = self.order_positions[source][local_ordinal]
        order = self.sampler.orders[source]
        if position + 1 < len(order):
            following = order[position + 1]
            self.pending[source] = (following, self.executor.submit(self._read, source, following))
        return images

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()

    def next_batch(self, maximum=None):
        segments = self.sampler.next_batch(maximum)
        if segments is None:
            return None
        pieces, targets, grips, sources = [], [], [], []
        for source, local_ordinal, ids in segments:
            ordinal = self.ordinals[source][local_ordinal]
            cached = self.buffers.get(source)
            if cached is None or cached[0] != ordinal:
                root, plan, manifest, numeric = self.caches[source]
                receipt = manifest['shards'][ordinal]
                images = self._load(source, local_ordinal)
                target, _ = self.normal.labels(plan, receipt, numeric)
                patches, centres, grip = self.normal.patch_data(self.codec, images, target, self.device)
                assert len(patches) == self.sampler.counts[source][local_ordinal]
                self.buffers[source] = (ordinal, patches, centres, grip)
            _, patches, centres, grip = self.buffers[source]
            index = ids.to(self.device)
            pieces.append(patches[index].float())
            targets.append(centres[index])
            grips.append(grip[index])
            sources.extend([source] * len(ids))
        return (torch.cat(pieces), torch.cat(targets), torch.cat(grips),
                torch.tensor(sources, device=self.device), self.sampler.state_dict())
