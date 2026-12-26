"""Hold the read position, time, regime and gate eligibility fixed across swaps."""
import sys

import numpy as np

from correlated_power import chain, report
from value_switch import SHIFTS, decide, trace

SWITCHES = (16, 32)
CONDITIONS = (*SHIFTS[:2], (0., 0.))
LABELS = ('0.4->-0.4', '-0.4->0.4', 'iid')
FIELDS = ('vs_none', 'vs_pooled', 'vs_last4', 'vs_shuffle', 'action_rate')


def generate(raw, means, rng):
    jitter = rng.uniform(-.4, .4, size=(len(raw), means.shape[1]))
    iid = raw/np.linalg.norm(raw, axis=2, keepdims=True)
    return np.concatenate([chain(raw, c+jitter) for c in means[:2]]+[iid])


def score(dots, neutral, positive, delta):
    """Inputs are one time and condition, batch by earlier position."""
    def mask(x):
        mode = decide(x)
        return np.where(mode > 0, positive[:, None], (mode == 0) & neutral[:, None])

    on = mask(dots)
    pooled = mask(dots.mean(1, keepdims=True))
    recent = mask(dots[:, -4:].mean(1, keepdims=True))
    expected = np.zeros_like(dots)
    for group in (neutral, positive & ~neutral):
        if group.any():
            expected[group] = on[group].mean(0)
    # Expectation over all permutations within each eligible group and column.
    def risk(m):
        return (m*delta[:, :-1]).sum()/delta.size

    loss = risk(on)
    return [loss, loss-risk(pooled), loss-risk(recent), loss-risk(expected), on.mean()]


def trial(old, new, rho, noise, seed, batch=16):
    results = []
    for switch in SWITCHES:
        rows = []
        for dots, _, neutral, positive, delta in trace(old, new, rho, noise, seed, batch,
                                                       switch, CONDITIONS, generate):
            groups = [np.split(x, len(CONDITIONS)) for x in (dots, neutral, positive, delta)]
            rows.append([score(*group) for group in zip(*groups, strict=True)])
        results.append(np.mean(rows, axis=0))
    return np.array(results)


if __name__ == '__main__':
    report(sys.stdout, trial, range(39700, 39732), ('switch16', 'switch32'), LABELS, FIELDS)
