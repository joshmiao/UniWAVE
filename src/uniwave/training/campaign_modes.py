"""Versioned update-level mode draws; independent of flow/noise RNG."""
import hashlib
import json
import math

MODES = ('joint', 'acwm', 'idm')
MODE_SCHEMA = 'uniwave-update-mode-sha256-v1'

def normalize_probabilities(values):
    if len(values) != 3 or any(isinstance(x, bool) or not math.isfinite(float(x)) or float(x) < 0 for x in values):
        raise ValueError('Three finite nonnegative mode weights are required')
    total = sum(float(x) for x in values)
    if total <= 0:
        raise ValueError('Mode weights cannot all be zero')
    return tuple(float(x) / total for x in values)

def mode_for_update(seed, update, probabilities):
    if type(seed) is not int or type(update) is not int or update < 0:
        raise ValueError('Mode seed and update must be integers, update nonnegative')
    probabilities = normalize_probabilities(probabilities)
    key = json.dumps([MODE_SCHEMA, seed, update], separators=(',', ':')).encode()
    # Exact 53-bit uniform draw; no Python hash or rank-local RNG consumption.
    value = (int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') >> 11) / 2**53
    cumulative = 0.0
    for mode, probability in zip(MODES, probabilities):
        cumulative += probability
        if value < cumulative:
            return mode
    return MODES[-1]
