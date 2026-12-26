"""Can measured readout power rank the benefit of amplification?"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from key_chain import tangent_samples
from lab import step
from lag_gain import CELLS, eligibility
from lag_quota import PAIRS, advantage
from rank_gain import perturb

RULES = ('weak', 'weak12', 'weak4', 'weak16d', 'weak64d',
         'gate', 'weighted', 'oracle')


def sketches(keys, seed):
    """Auxiliary delta states with independent random signs for each write."""
    batch, length, dim = keys.shape
    rng = np.random.default_rng([seed, 38])
    values = rng.choice([-1., 1.], (batch, length, 64))
    state = np.zeros((batch, dim, 64))
    for n in range(1, length):
        key = keys[:, n]
        state, _ = step(state, key, values[:, n], key)
        if n > BEFORE:
            reads = keys[:, 1:n] @ state
            yield tuple((reads[:, :, :d]**2).mean((1, 2)) for d in (16, 64))


def scores(power, gate, projected):
    # The latest write always has unit power and a saturated gate.
    p, g = power[:, :-1], gate[:, :-1]
    return np.stack([-p.mean(1), -p[:, -12:].mean(1), -p[:, -4:].mean(1),
                     -projected[0], -projected[1], -(g*g).mean(1),
                     -(p*g*g).mean(1)])


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    samples = tangent_samples(keys[:, 1:])
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.11, 1.13), with_power=True)
    rows = []
    for n, (row, projected) in enumerate(zip(trace, sketches(keys, seed), strict=True), BEFORE+1):
        active, _, effects, power, gate = row
        _, _, allowed = eligibility(samples[:, :n-2], active)
        delta = effects[1]-effects[0]
        rank = np.vstack([scores(power, gate, projected), -delta])
        rows.append(advantage(rank[:, allowed], delta[allowed])/batch)
    return np.mean(rows, axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'rule', 'vs_shuffle', 'vs_shuffle_se',
                     'vs_gate', 'vs_gate_se'])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(trial, [(*pair, *cell, seed)
                                                   for seed in range(38700, 38764)])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
                for rule, y in zip(RULES, x.T, strict=True):
                    diff = y-x[:, RULES.index('gate')]
                    stats = [v for z in (y, diff) for v in (z.mean(), z.std(ddof=1)/np.sqrt(len(z)))]
                    writer.writerow([*pair, *cell, rule, *[f'{v:.10g}' for v in stats]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
