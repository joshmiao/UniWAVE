"""Stateless one-trajectory sampling from each adjacent two-rank stratum."""
import hashlib
import json

import torch

PAIRED_AUX_SCHEMA = 'uniwave-aux-adjacent-rank-pairs-v1'


def paired_auxiliary_indices(eligible, eligible_counts, *, rank, mode_seed, update):
    """Return this rank's chosen index and the pair's importance multiplier.

    Both ranks reproduce the same CPU draw over their combined eligible list.
    The selected trajectory's valid-command sum is weighted by pair population,
    before the caller's unchanged global valid-command normalization.
    """
    counts = [int(value) for value in eligible_counts]
    if len(counts) % 2 or not 0 <= rank < len(counts) or any(x < 0 for x in counts):
        raise ValueError('Adjacent auxiliary pairs require nonnegative even-world counts')
    if type(mode_seed) is not int or type(update) is not int or update < 0:
        raise ValueError('Stateless auxiliary sampling requires integer seed and absolute update')
    indices = eligible.nonzero(as_tuple=False).flatten()
    if indices.numel() != counts[rank]:
        raise ValueError('Local eligible count differs from gathered auxiliary population')
    first = rank // 2 * 2
    population = counts[first] + counts[first + 1]
    if not population:
        return indices[:0], 0
    key = json.dumps([PAIRED_AUX_SCHEMA, mode_seed, update, rank // 2], separators=(',', ':'))
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    choice = int(torch.randint(population, (1,), generator=generator))
    offset = 0 if rank == first else counts[first]
    if offset <= choice < offset + counts[rank]:
        return indices[choice - offset:choice - offset + 1], population
    return indices[:0], population
