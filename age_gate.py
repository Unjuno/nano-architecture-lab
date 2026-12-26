"""Age-only output gates for an unknown number of accepted writes."""
import csv
import sys

import numpy as np

from beta_schedule import gains, predict
from lab import step

LENGTHS = (3, 7, 15, 31, 63)


def bounds(age, dim=15, sigma=.03):
    """Target signal and bounds on noisy output power over all write positions."""
    r = 1 - 1 / dim
    c = 1 - 2 / dim + 2 / (dim * (dim + 2))
    signal = r**age
    upper = 1 + sigma**2
    lower = upper - r * (signal - c**age)
    return signal, lower, upper


def age_gate(age, dim=15, sigma=.03, guarded=True):
    """Minimize worst excess loss over the position-aware gate at the given age."""
    age = np.asarray(age)
    signal, lower, upper = bounds(age, dim, sigma)
    gate = signal / np.sqrt(lower * upper)
    if guarded:
        gate = np.maximum(gate, 2 * signal / lower - 1)
    return np.where(age == 0, 1., np.minimum(1., gate))


def methods(length, actual_dim, sigma=.03):
    rates = np.ones(length)
    age = np.arange(length)[::-1]
    return {'open': rates,
            'minimax': age_gate(age, sigma=sigma, guarded=False),
            'guarded': age_gate(age, sigma=sigma),
            'matched': age_gate(age, actual_dim, sigma),
            'position': gains(actual_dim, rates, sigma)}


def prefixes(keys, lengths=LENGTHS, sigma=.03):
    """Advance one state. Only the evaluator knows the final stopping point."""
    batch, count, dim = keys.shape
    state = np.zeros((batch, dim, count))
    basis = np.eye(count)
    for i in range(count):
        key = keys[:, i]
        state, _ = step(state, key, basis[i], key)
        if i in lengths:
            response = keys[:, :i+1] @ state[:, :, :i+1]
            power = (response**2).sum(-1) + sigma**2
            signal = np.diagonal(response, axis1=1, axis2=2)
            yield i, power, signal


def simulate(dim, seed, batch=64):
    rng = np.random.default_rng([seed, dim])
    keys = rng.normal(size=(batch, max(LENGTHS)+1, dim+1))
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    anchor = keys[:, :1]
    keys[:, 1:] -= (keys[:, 1:] * anchor).sum(-1, keepdims=True) * anchor
    keys[:, 1:] /= np.linalg.norm(keys[:, 1:], axis=-1, keepdims=True)
    scores = {}
    for length, power, signal in prefixes(keys):
        for name, later in methods(length, dim).items():
            g = np.r_[1., later]
            error = 1 + g**2 * power - 2*g * signal
            scores[length, name] = error.mean(0)
    return scores


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'length', 'method', 'theory', 'observed', 'se',
                     'vs_open', 'vs_open_se', 'vs_position', 'vs_position_se',
                     'worst_position_delta_theory', 'anchor', 'latest'])
    for dim in (15, 5):
        samples = [simulate(dim, seed) for seed in range(27800, 27928)]
        means = {k: np.array([s[k][1:].mean() for s in samples]) for k in samples[0]}
        for length in LENGTHS:
            rates = np.ones(length)
            base = predict(dim, rates)
            for name, gate in methods(length, dim).items():
                theory = predict(dim, rates, gate=gate)
                x = means[length, name]
                stats = [theory.mean()]
                for group in (x, x-means[length, 'open'], x-means[length, 'position']):
                    stats.extend((group.mean(), group.std(ddof=1) / np.sqrt(len(group))))
                edges = np.mean([s[length, name][[0, -1]] for s in samples], axis=0)
                stats.extend([(theory-base).max(), *edges])
                writer.writerow([dim, length, name, *[f'{v:.10g}' for v in stats]])


if __name__ == '__main__':
    run(sys.stdout)
