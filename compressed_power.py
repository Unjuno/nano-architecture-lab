"""Compare recurrent approximations to output power on paired coordinate frames."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from key_switch import BEFORE, OFFSETS, gates, streams
from switch_power import calibrate, powers

LENGTHS = tuple(BEFORE + n for n in OFFSETS)


def compressed(keys, lengths=LENGTHS, sigma=.03):
    """Project C back to a diagonal matrix or a multiple of I after every write."""
    batch, _, width = keys.shape
    diag = np.zeros((batch, width))
    scalar = 0.
    for i, k in enumerate(keys.transpose(1, 0, 2)):
        sq = k*k
        diag += sq * (1 + (sq*diag).sum(1, keepdims=True) - 2*diag)
        scalar += (1-scalar)/width
        if i in lengths:
            queries = keys[:, 1:i+1]
            yield i, {'diagonal': np.einsum('btd,bd->bt', queries**2, diag) + sigma**2,
                      'scalar': scalar + sigma**2}


def trial(dim, seed):
    result = {}
    for rotated, aligned in zip(streams(dim, seed), streams(dim, seed, aligned=True)):
        old, new, keys = rotated
        if old == new:
            continue
        exact = dict(powers(keys, LENGTHS))
        approx = dict(compressed(keys))
        axis = dict(compressed(aligned[2]))
        for n, power, signal in prefixes(keys, LENGTHS):
            path = gates(keys[:, 1:n+1])['path']
            # Dot products, target coefficients and exact power are rotation invariant.
            estimates = {'none': 1., 'full': exact[n], **approx[n],
                         'axis_diagonal': axis[n]['diagonal']}
            for name, p in estimates.items():
                g = calibrate(path, p)
                error = 1 + g*g*power[:, 1:] - 2*g*signal[:, 1:]
                result[old, new, n-BEFORE, name] = [
                    error.mean(), np.abs(p-power[:, 1:]).mean(),
                    error[:, :BEFORE].mean(), error[:, BEFORE:].mean()]
    return result


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'old', 'new', 'offset', 'method', 'risk', 'power_mae',
                     'before', 'after', 'vs_none', 'none_se', 'vs_full', 'full_se',
                     'vs_diagonal', 'diagonal_se'])
    for dim in (15, 5):
        trials = [trial(dim, seed) for seed in seeds]
        data = {key: np.array([t[key] for t in trials]) for key in trials[0]}
        for key, values in data.items():
            stats = list(values.mean(0))
            for ref in ('none', 'full', 'diagonal'):
                diff = values[:, 0] - data[key[:-1] + (ref,)][:, 0]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, *key, *[f'{x:.10g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(29364, 29492) if args.holdout else range(29300, 29364))
