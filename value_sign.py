"""Control both amplification paths from observed adjacent value cosines."""
import sys
from collections import deque

import numpy as np

from correlated_power import chain, effects, report
from dimension_shift import BEFORE, shift_keys, trace_keys
from lab import step
from power_threshold import CUT
from rank_gain import perturb
from streaming_power import MeanPower
from trend_gain import classify

CORRS = (-.4, -.2, 0., .2, .4)
RULES = ('keys', 'extra', 'recent', 'pooled', 'known')
FIELDS = ('vs_none', 'vs_keys', 'full_rate', 'extra_rate')


def score(full, extra, weak, base, change, recent, pooled, known):
    estimates = np.stack([np.zeros_like(recent), pooled, recent, pooled, known])
    # Treat numerical ties at the two cutoffs as neutral.
    estimates = np.round(estimates, 12)
    negative = estimates < -.15
    positive = estimates > .15
    on = full & ~negative
    on[1] = full
    add = extra & ~negative & (weak | positive)
    loss = on*base+add*change
    return np.stack([loss, loss-loss[0], on, add], axis=-1)


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    rng = np.random.default_rng([seed, 41])
    raw = rng.normal(size=(*keys.shape[:2], 16))
    jitter = rng.choice([-.4, .4], size=(batch, keys.shape[1]-1))
    values = np.concatenate([chain(raw, c+jitter) for c in CORRS])
    known = np.repeat(CORRS, batch)
    count = len(CORRS)
    state = np.zeros((len(values), keys.shape[2], 16))
    tracker = MeanPower(keys[:, 0])
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.19,), with_power=True)
    rows = []
    dots = deque(maxlen=12)
    total = np.zeros(len(values))
    for n in range(keys.shape[1]):
        key = np.tile(keys[:, n], (count, 1))
        state, _ = step(state, key, values[:, n], key)
        if n:
            power = tracker.push(keys[:, n])
        if n >= 2:
            dots.append((values[:, n]*values[:, n-1]).sum(1))
            total += dots[-1]
        if n <= BEFORE:
            continue
        active, _, _, _, g = next(trace)
        k = keys[:, 1:n+1]
        overlap = np.clip(abs((k[:, 1:]*k[:, :-1]).sum(2)), 0., 1.)
        gain = np.where(classify(overlap) == 2, 1.17, 1.13)
        reads = np.tile(k, (count, 1, 1)) @ state
        p = (reads**2).sum(2)
        s = (reads*values[:, 1:n+1]).sum(2)
        gate = np.tile(g, (count, 1))
        y = score(np.tile(active[0], count), np.tile(active[2] & ~active[0], count),
                  np.tile(power < CUT, count), effects(gate, p, s, np.tile(gain, count)[:, None]),
                  effects(gate, p, s, 1.19), np.mean(dots, axis=0),
                  total/(n-1), known)
        rows.append(y.reshape(len(RULES), count, batch, len(FIELDS)).mean(2))
    return np.mean(rows, axis=0)


if __name__ == '__main__':
    report(sys.stdout, trial, range(39400, 39432), RULES, CORRS, FIELDS)
