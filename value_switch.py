"""Does tracking the current value correlation improve recall across a reversal?"""
import sys

import numpy as np

from correlated_power import chain, report
from dimension_shift import BEFORE, shift_keys, trace_keys
from lab import step
from power_threshold import CUT
from rank_gain import perturb
from streaming_power import MeanPower
from trend_gain import classify

SHIFTS = ((.4, -.4), (-.4, .4), (.4, .4), (-.4, -.4), (0., 0.))
LABELS = tuple(f'{a:g}->{b:g}' for a, b in SHIFTS)
WINDOWS = (4, 12, 20)
RULES = ('pooled', 'last4', 'last12', 'last20', 'known')
FIELDS = ('delay', 'wrong', 'vs_none', 'vs_pooled', 'old_diff', 'new_diff')


def schedule(length, switch, shifts=SHIFTS):
    # Column i controls the write numbered i+1, with anchor at zero.
    return np.array([np.where(np.arange(length) < switch, a, b) for a, b in shifts])


def trace(old, new, rho, noise, seed, batch, switch=BEFORE, shifts=SHIFTS, generator=None):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    rng = np.random.default_rng([seed, 41])
    raw = rng.normal(size=(*keys.shape[:2], 16))
    means = schedule(keys.shape[1]-1, switch, shifts)
    if generator is None:
        jitter = rng.choice([-.4, .4], size=(batch, keys.shape[1]-1))
        values = np.concatenate([chain(raw, c+jitter) for c in means])
    else:
        values = generator(raw, means, rng)
    count = len(shifts)
    state = np.zeros((len(values), keys.shape[2], 16))
    tracker = MeanPower(keys[:, 0])
    path = trace_keys(keys, old, new, 12, extra_gains=(1.19,), with_power=True)
    for n in range(keys.shape[1]):
        key = np.tile(keys[:, n], (count, 1))
        state, _ = step(state, key, values[:, n], key)
        if n:
            power = tracker.push(keys[:, n])
        if n <= BEFORE:
            continue
        active, _, _, _, g = next(path)
        k = keys[:, 1:n+1]
        overlap = np.clip(abs((k[:, 1:]*k[:, :-1]).sum(2)), 0., 1.)
        gain = np.where(classify(overlap) == 2, 1.17, 1.13)
        reads = np.tile(k, (count, 1, 1)) @ state
        v = values[:, 1:n+1]
        dots = (v[:, 1:]*v[:, :-1]).sum(2)
        p = (reads**2).sum(2)+.03**2
        s = (reads*v).sum(2)
        gate = np.tile(g, (count, 1))
        mult = np.where(active[0], gain, 1.19)
        up = np.minimum(1., gate*np.tile(mult, count)[:, None])
        delta = (up-gate)*((up+gate)*p-2*s)
        # Neutral and positive decisions. Negative always disables amplification.
        neutral = active[0] | (active[2] & (power < CUT))
        positive = active[0] | active[2]
        yield (dots, np.repeat(means[:, n-1], batch), np.tile(neutral, count),
               np.tile(positive, count), delta)


def decide(x):
    x = np.round(x, 12)
    return (x > .15).astype(int)-(x < -.15)


def trial(old, new, rho, noise, seed, batch=16):
    errors, losses = [], []
    for dots, known, neutral, positive, delta in trace(old, new, rho, noise, seed, batch):
        estimates = [dots.mean(1), *[dots[:, -w:].mean(1) for w in WINDOWS], known]
        mode = decide(np.stack(estimates))
        errors.append(mode != mode[-1])
        on = np.where(mode > 0, positive, (mode == 0) & neutral)
        # Partition by query age, keeping the same denominator for both terms.
        pre = on*delta[:, :BEFORE].sum(1)/delta.shape[1]
        post = on*delta[:, BEFORE:].sum(1)/delta.shape[1]
        losses.append(np.stack([pre+post, pre+post-(pre+post)[0],
                                pre-pre[0], post-post[0]], axis=-1))
    delay = np.logical_and.accumulate(errors, axis=0).sum(0)
    stats = np.concatenate([delay[..., None], np.sum(errors, axis=0)[..., None],
                            np.mean(losses, axis=0)], axis=-1)
    return stats.reshape(len(RULES), len(SHIFTS), batch, len(FIELDS)).mean(2)


if __name__ == '__main__':
    report(sys.stdout, trial, range(39500, 39532), RULES, LABELS, FIELDS)
