"""Store the next-value cosine by a delayed delta write on the earlier key."""
import sys

import numpy as np

from correlated_power import report
from dimension_shift import shift_keys
from rank_gain import perturb
from sign_alignment import CONDITIONS, LABELS, generate
from value_switch import BEFORE, decide, trace

WIDTHS = (16, 64, 256)
RULES = ('pooled', 'exact', 'linear', 'quadratic', 'fourier16', 'fourier64', 'fourier256')
FIELDS = ('vs_pooled', 'vs_exact', 'margin80', 'mode_error', 'action_error', 'vs_none')


def frequencies(dim, seed, width=256):
    return np.random.default_rng([42, seed]).normal(size=(dim, width//2))


def fourier(keys, omega, scale=.2):
    angles = (keys @ omega)/scale
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=-1)/np.sqrt(omega.shape[1])


def features(keys, omega):
    quadratic = (keys[..., :, None]*keys[..., None, :]).reshape(*keys.shape[:-1], -1)
    return [keys, quadratic, *[fourier(keys, omega[:, :w//2]) for w in WIDTHS]]


class DeltaMemory:
    """Independent scalar memories sharing the same feature map across conditions."""

    def __init__(self, batch, width, conditions):
        self.state = np.zeros((batch, width, conditions))

    def write(self, feature, value):
        prediction = np.einsum('bd,bdc->bc', feature, self.state)
        self.state += feature[:, :, None]*(value-prediction)[:, None, :]

    def read(self, queries):
        return (queries @ self.state).transpose(2, 0, 1)


def score(estimates, neutral, positive, delta):
    # Inputs: rules x conditions x batch x older positions.
    mode = decide(estimates)
    on = np.where(mode > 0, positive[..., None], (mode == 0) & neutral[..., None])
    risk = (on*delta[..., :-1]).sum(-1)/delta.shape[-1]
    diff = risk-risk[0]
    return np.stack([diff, risk-risk[1], diff-.8*diff[1],
                     (mode != mode[1]).mean(-1), (on != on[1]).mean(-1), risk], axis=-1)


def replay(rows, writes, queries, batch):
    count = len(CONDITIONS)
    memories = [DeltaMemory(batch, x.shape[-1], count) for x in writes]
    result = []
    written = 0
    for dots, _, neutral, positive, delta in rows:
        dots = dots.reshape(count, batch, -1)
        n = dots.shape[-1]
        # The first scored prefix has 24 completed pairs. Never write the latest key.
        while written < n:
            for memory, x in zip(memories, writes, strict=True):
                memory.write(x[:, written], dots[:, :, written].T)
            written += 1
        predictions = [m.read(q[:, :n]) for m, q in zip(memories, queries, strict=True)]
        estimates = np.stack([np.broadcast_to(dots.mean(-1, keepdims=True), dots.shape),
                              dots, *predictions])
        y = score(estimates, neutral.reshape(count, batch), positive.reshape(count, batch),
                  delta.reshape(count, batch, -1))
        result.append(y.mean(2))
    return np.mean(result, axis=0)


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)[:, 1:]
    x = features(keys, frequencies(keys.shape[-1], 0))
    rows = trace(old, new, rho, noise, seed, batch, BEFORE, CONDITIONS, generate)
    return replay(rows, x, x, batch)


if __name__ == '__main__':
    report(sys.stdout, trial, range(39900, 39932), RULES, LABELS, FIELDS)
