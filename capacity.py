"""All-position recall under selective writes, averaged analytically over values."""
import csv
import sys

import numpy as np

from lab import unit
from sequence import DIM, encode


def policies(keys, rng):
    count = len(keys)
    order = rng.permutation(np.arange(1, count))
    aligned = np.argsort(np.abs(keys[1:] @ keys[0])) + 1
    yield 'full', np.ones(count)
    for budget in (DIM // 2, DIM):
        for name, indices in [('prefix', np.arange(1, count)),
                              ('random', order), ('low_overlap', aligned)]:
            rates = np.zeros(count)
            rates[0] = rates[indices[:budget - 1]] = 1.
            yield f'{name}_{budget}', rates
        rates = np.full(count, (budget - 1) / (count - 1))
        rates[0] = 1.
        yield f'soft_{budget}', rates


def readers(keys, rates, matrix, sigma):
    yield 'raw', keys
    # Best shared scalar output gate, with or without write-status masking.
    response = keys @ matrix
    signal = np.diag(response)
    power = (response**2).sum(1) + sigma**2
    active = rates > 0
    yield 'masked', active[:, None] * keys
    for name, mask in [('scaled', np.ones_like(active)), ('both', active)]:
        gate = np.clip(signal[mask].sum() / power[mask].sum(), 0., 1.)
        yield name, gate * mask[:, None] * keys
    # One minimum-risk linear query per target, using the full write history.
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    if sigma:
        gain = s / (s**2 + sigma**2)
    else:
        gain = np.divide(1., s, out=np.zeros_like(s), where=s > 1e-12)
    yield 'oracle', (vt.T * gain) @ u.T


def risk(query, matrix, sigma):
    residual = query @ matrix - np.eye(matrix.shape[1])
    return (residual**2).sum(1) + sigma**2 * (query**2).sum(1)


def trial(count, seed):
    rng = np.random.default_rng([seed, count])
    keys = unit(rng.normal(size=(count, DIM)))
    scores = {}
    for name, rates in policies(keys, rng):
        # Identity values expose the coefficients of each independent write.
        matrix = encode(keys, np.eye(count)[None], rates)[0]
        for sigma in (0., .03):
            for reader, query in readers(keys, rates, matrix, sigma):
                errors = risk(query, matrix, sigma)
                scores[name, sigma, reader] = [errors[0], errors[1:].mean(),
                                               errors.mean()]
    return scores


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['count', 'policy', 'sigma', 'reader', 'first', 'other',
                     'mean', 'first_delta', 'first_se', 'mean_delta', 'mean_se'])
    for count in (16, 24, 32, 64):
        samples = [trial(count, seed) for seed in range(40, 168)]
        for key in samples[0]:
            name, sigma, reader = key
            scores = np.array([sample[key] for sample in samples])
            paired = scores - [sample['full', sigma, reader] for sample in samples]
            delta = paired.mean(0)
            se = paired.std(0, ddof=1) / np.sqrt(len(samples))
            stats = (*scores.mean(0), delta[0], se[0], delta[2], se[2])
            writer.writerow([count, name, sigma, reader,
                             *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
