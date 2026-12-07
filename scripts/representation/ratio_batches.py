"""Explicit source exposure budgets; independent cycles reuse the original patch stream."""

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

import hashlib, json
from scripts.representation.mixed_batches import PatchSampler

class RatioSampler:

    def __init__(self, counts, batch_size, seed, source_budgets, state=None):
        self.counts = [list(map(int, c)) for c in counts]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.totals = list(map(int, source_budgets))
        assert len(self.totals) == 2 and self.totals[0] > 0 and (self.totals[1] >= 0)
        self.source_totals = [sum(c) for c in self.counts]
        self.source_cycles = [0, 0]
        self.seen = [0, 0]
        self.batch_number = 0
        self.identity = {'algorithm': 'independent-source-cycles-original-combined-order-rational-budget-v1', 'counts_sha256': hashlib.sha256(json.dumps(self.counts).encode()).hexdigest(), 'batch_size': self.batch_size, 'seed': self.seed, 'source_exposure_budgets': self.totals}
        self.streams = [PatchSampler(self.counts, self.batch_size, self.seed) for _ in (0, 1)]
        if state is not None:
            assert state['identity'] == self.identity
            self.source_cycles = list(state['source_cycles'])
            self.seen = list(state['seen'])
            self.batch_number = state['batch_number']
            self.streams = [PatchSampler(self.counts, self.batch_size, self.seed, epoch=self.source_cycles[s], state=state['source_sampler_states'][s]) for s in (0, 1)]
            for s in (0, 1):
                assert 0 <= self.seen[s] <= self.totals[s] and self.streams[s].seen[1 - s] == 0
                assert self.seen[s] == self.source_cycles[s] * self.source_totals[s] + self.streams[s].seen[s]
            assert self.seen[0] == sum(self.seen) * self.totals[0] // sum(self.totals)

    def state_dict(self):
        return {'identity': self.identity.copy(), 'source_cycles': list(self.source_cycles), 'seen': list(self.seen), 'batch_number': self.batch_number, 'source_sampler_states': [s.state_dict() for s in self.streams]}

    def _take(self, source, amount):
        result = []
        while amount:
            stream = self.streams[source]
            remaining = self.source_totals[source] - stream.seen[source]
            if remaining == 0:
                self.source_cycles[source] += 1
                stream = PatchSampler(self.counts, self.batch_size, self.seed, epoch=self.source_cycles[source])
                self.streams[source] = stream
                remaining = self.source_totals[source]
            take = min(amount, remaining)
            result.extend(stream._take(source, take))
            self.seen[source] += take
            amount -= take
        return result

    def next_batch(self, maximum=None):
        remaining = sum(self.totals) - sum(self.seen)
        if not remaining:
            return None
        amount = min(self.batch_size, remaining, maximum if maximum is not None else remaining)
        assert amount > 0
        prefix = sum(self.seen) + amount
        real = prefix * self.totals[0] // sum(self.totals) - self.seen[0]
        synthetic = amount - real
        assert 0 <= real <= self.totals[0] - self.seen[0] and 0 <= synthetic <= self.totals[1] - self.seen[1]
        result = self._take(0, real) + self._take(1, synthetic)
        self.batch_number += 1
        return result
