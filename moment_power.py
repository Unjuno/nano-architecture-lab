"""Predict readout power from the path gate's existing overlap history."""
import csv
import sys

import numpy as np

from age_gate import prefixes
from compressed_power import LENGTHS
from key_chain import tangent
from key_switch import BEFORE, gates, streams
from switch_power import calibrate


def predicted_power(squared, dim, sigma=.03):
    """Compute each query's mean power by reversing a three-moment recursion."""
    r = np.broadcast_to(np.asarray(dim, dtype=float), (len(squared),)) - 1
    u = 1 - squared
    decay = 1 - u / r[:, None]
    # Expected trace deficit at the query's own write.
    trace = np.empty((len(r), squared.shape[1]+1))
    trace[:, 0] = r
    trace[:, 1:] = r[:, None] * np.cumprod(decay, axis=1)
    result = np.empty_like(trace)
    a, b, c = np.ones_like(r), np.zeros_like(r), np.zeros_like(r)
    result[:, -1] = 1 + sigma**2
    for j in reversed(range(squared.shape[1])):
        x, y = squared[:, j], u[:, j]
        t = y*y / (r*(r+2))
        cross = x*y/r - t
        a, b, c = (a*(1-2*y/r+2*t) - 2*t*b,
                   a*cross + b*(x-y/r-cross),
                   a*t + b*(y/r-t) + c*decay[:, j])
        result[:, j] = 1 - (b+c)*trace[:, j] + sigma**2
    return result


def trial(dim, seed):
    results = {}
    for old, new, keys in streams(dim, seed):
        if old == new:
            continue
        for n, power, signal in prefixes(keys, LENGTHS):
            k = keys[:, 1:n+1]
            path = gates(k)['path']
            squared = np.clip((k[:, 1:]*k[:, :-1]).sum(-1)**2, 0., 1.)
            d = tangent(k)
            estimates = {'none': 1., 'full': power[:, 1:],
                         'scalar': 1-(1-1/16)**(n+1)+.03**2,
                         'effective': (1-(1-1/d)**n+.03**2)[:, None],
                         'moment': predicted_power(squared, d),
                         'known': predicted_power(squared, dim)}
            for name, p in estimates.items():
                g = calibrate(path, p)
                loss = 1 + g*g*power[:, 1:] - 2*g*signal[:, 1:]
                results[old, new, n-BEFORE, name] = [
                    loss.mean(), np.abs(p-power[:, 1:]).mean()]
    return results


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'old', 'new', 'offset', 'method', 'risk', 'power_mae',
                     'vs_none', 'none_se', 'vs_full', 'full_se', 'vs_scalar', 'scalar_se'])
    for dim in (15, 5):
        trials = [trial(dim, seed) for seed in range(29500, 29564)]
        data = {key: np.array([t[key] for t in trials]) for key in trials[0]}
        for key, values in data.items():
            stats = list(values.mean(0))
            for ref in ('none', 'full', 'scalar'):
                diff = values[:, 0] - data[key[:-1] + (ref,)][:, 0]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, *key, *[f'{x:.10g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
