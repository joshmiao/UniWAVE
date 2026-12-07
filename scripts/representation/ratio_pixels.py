"""Full normal cache provider: exact ratio streams and one next CPU shard/source."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

from concurrent.futures import ThreadPoolExecutor
import torch
from scripts.representation.mixed_batches import PatchSampler
from scripts.representation.ratio_batches import RatioSampler

class RatioPixels:

    def __init__(self, caches, normal, codec, device, batch_size, seed, source_budgets, state=None, *, prefetch=True):
        self.caches, self.normal, self.codec, self.device = (caches, normal, codec, device)
        self.ordinals = []
        counts = []
        assert len(caches) == 2
        for root, plan, manifest, numeric in caches:
            ordinals = list(manifest.get('_selected_shard_ordinals', range(len(manifest['shards']))))
            source_counts = []
            for ordinal in ordinals:
                r = manifest['shards'][ordinal]
                windows = r['stop'] - r['start']
                if '_selection_ids' in manifest:
                    selected = set(manifest['_selection_ids'])
                    windows = sum((e in selected for e, _ in manifest['_parent_windows'][r['start']:r['stop']]))
                if '_analysis_window_indices' in manifest:
                    wanted = set(manifest['_analysis_window_indices'])
                    windows = sum((i in wanted for i in range(r['start'], r['stop'])))
                assert windows > 0
                source_counts.append(windows * 48 * codec.pack_size)
            self.ordinals.append(ordinals)
            counts.append(source_counts)
        assert [sum(v) for v in counts] == [c[1]['patch_count'] for c in caches]
        self.sampler = RatioSampler(counts, batch_size, seed, source_budgets, state)
        self.buffers = {}
        self.pending = {}
        self.executor = ThreadPoolExecutor(max_workers=2) if prefetch else None

    def _read(self, source, local_ordinal):
        """Use normal validation and selected receipt/images for Clean or analysis windows."""
        root, plan, manifest, numeric = self.caches[source]
        ordinal = self.ordinals[source][local_ordinal]
        iterator = self.normal.iter_shards(root, manifest, [ordinal])
        try:
            got, receipt, images = next(iterator)
            assert got == ordinal
            return (receipt, images)
        finally:
            if hasattr(iterator, 'close'):
                iterator.close()

    def _load(self, source, local_ordinal):
        pending = self.pending.pop(source, None)
        if pending is not None:
            wanted, future = pending
            loaded = future.result()
            if wanted == local_ordinal:
                return loaded
        return self._read(source, local_ordinal)

    def _following(self, segments, index):
        """Predict only a physical shard read; never advance the sampler or its RNG."""
        source, ordinal, _ = segments[index]
        for s, nxt, _ in segments[index + 1:]:
            if s == source:
                return nxt
        if self.sampler.seen[source] >= self.sampler.totals[source]:
            return None
        stream = self.sampler.streams[source]
        position, offset = stream.cursor[source]
        order = stream.orders[source]
        if position < len(order):
            if order[position] != ordinal:
                return order[position]
            if position + 1 < len(order):
                return order[position + 1]
        following = PatchSampler(self.sampler.counts, self.sampler.batch_size, self.sampler.seed, epoch=self.sampler.source_cycles[source] + 1)
        return following.orders[source][0]

    def _queue(self, source, ordinal):
        if self.executor is None or ordinal is None:
            return
        if self.buffers.get(source, (None,))[0] == ordinal:
            return
        pending = self.pending.get(source)
        if pending is not None:
            if pending[0] == ordinal:
                return
            pending[1].result()
            self.pending.pop(source)
        self.pending[source] = (ordinal, self.executor.submit(self._read, source, ordinal))
        assert len(self.pending) <= 2

    def next_batch(self, maximum=None):
        segments = self.sampler.next_batch(maximum)
        if segments is None:
            return None
        pieces, targets, grips, sources = ([], [], [], [])
        for index, (source, local_ordinal, ids) in enumerate(segments):
            cached = self.buffers.get(source)
            if cached is None or cached[0] != local_ordinal:
                root, plan, manifest, numeric = self.caches[source]
                receipt, images = self._load(source, local_ordinal)
                target, _ = self.normal.labels(plan, receipt, numeric)
                patches, centres, grip = self.normal.patch_data(self.codec, images, target, self.device)
                assert len(patches) == self.sampler.counts[source][local_ordinal]
                self.buffers[source] = (local_ordinal, patches, centres, grip)
            _, patches, centres, grip = self.buffers[source]
            gpuids = ids.to(self.device)
            pieces.append(patches[gpuids].float())
            targets.append(centres[gpuids])
            grips.append(grip[gpuids])
            sources.extend([source] * len(ids))
            self._queue(source, self._following(segments, index))
        return (torch.cat(pieces), torch.cat(targets), torch.cat(grips), torch.tensor(sources, device=self.device), self.sampler.state_dict())

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
