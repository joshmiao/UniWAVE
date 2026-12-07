"""Opt-in Heun on the native schedule; the final interval stays Euler."""
import torch


def integrate_heun(sequence, timesteps, deltas, *, predict, step, condition, clean):
    """Use original native deltas/dtype; each corrector recomputes the full field."""
    if len(timesteps) != len(deltas) or len(timesteps) < 1:
        raise ValueError('One native timestep and delta per nonempty interval required')
    for index, (timestep, delta) in enumerate(zip(timesteps, deltas)):
        sequence = torch.where(condition, clean, sequence)
        first = predict(sequence, timestep)
        trial = torch.where(condition, clean, step(first, delta, sequence))
        if index == len(timesteps) - 1:
            sequence = trial
        else:
            second = predict(trial, timesteps[index + 1])
            # Deliberately native arithmetic: no FP32 state or reconstructed dt.
            average = (first + second) / 2
            sequence = torch.where(condition, clean, step(average, delta, sequence))
    return sequence
