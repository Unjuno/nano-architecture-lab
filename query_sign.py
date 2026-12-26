"""Match gain decisions to individual recall positions in the observed prefix."""
import sys

import numpy as np

from correlated_power import report
from value_switch import BEFORE, LABELS, SHIFTS, decide, trace

RULES = ('pooled', 'last4', 'before4', 'after4', 'next', 'after12')
FIELDS = ('rate', 'vs_none', 'vs_pooled', 'vs_last4', 'vs_shuffle', 'old_diff', 'new_diff')


def local(dots, width, after):
    # One output for each older query j. dots[j] joins j to j+1.
    index = np.arange(dots.shape[1])
    if after:
        start, stop = index, np.minimum(index+width, len(index))
    else:
        start, stop = np.maximum(0, index-width), index
    sums = np.pad(dots.cumsum(1), ((0, 0), (1, 0)))
    return (sums[:, stop]-sums[:, start])/np.maximum(1, stop-start)


def score(dots, neutral, positive, delta):
    averages = np.stack([np.broadcast_to(dots.mean(1, keepdims=True), dots.shape),
                         np.broadcast_to(dots[:, -4:].mean(1, keepdims=True), dots.shape),
                         local(dots, 4, False), local(dots, 4, True), dots,
                         local(dots, 12, True)])
    mode = decide(averages)
    on = np.where(mode > 0, positive[:, None], (mode == 0) & neutral[:, None])
    # No assignment to the latest query, whose gate is saturated.
    loss = on*delta[:, :-1]
    n = delta.shape[1]
    rate = on.mean(2)
    risk = loss.sum(2)/n
    shuffled = rate*delta[:, :-1].sum(1)/n
    diff = loss-loss[0]
    return np.stack([rate, risk, risk-risk[0], risk-risk[1], risk-shuffled,
                     diff[:, :, :BEFORE].sum(2)/n, diff[:, :, BEFORE:].sum(2)/n], axis=-1)


def trial(old, new, rho, noise, seed, batch=16, switch=BEFORE):
    rows = []
    for dots, _, neutral, positive, delta in trace(old, new, rho, noise, seed, batch, switch):
        y = score(dots, neutral, positive, delta)
        rows.append(y.reshape(len(RULES), len(SHIFTS), batch, len(FIELDS)).mean(2))
    return np.mean(rows, axis=0)


if __name__ == '__main__':
    report(sys.stdout, trial, range(39600, 39632), RULES, LABELS, FIELDS)
