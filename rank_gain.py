"""Gate readout amplification with a streaming second moment of observed keys."""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN, dimensions, multipliers
from age_gate import prefixes
from compressed_power import LENGTHS
from key_switch import path_gate, streams

NOISE = (0., .01, .05, .1)
THRESHOLDS = (1e-7, .02, .04)
FIELDS = ('active', 'risk', 'vs_none', 'vs_fixed', 'vs_adaptive', 'margin')


def perturb(keys, seed, amount):
    """Paired unit noise in the anchor complement, followed by normalization."""
    if amount == 0:
        return keys
    anchor = keys[:, :1]
    rng = np.random.default_rng([seed, 22])
    noise = rng.normal(size=keys[:, 1:].shape)
    noise -= (noise*anchor).sum(-1, keepdims=True)*anchor
    noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
    observed = keys[:, 1:] + amount*noise
    observed /= np.linalg.norm(observed, axis=-1, keepdims=True)
    return np.concatenate([anchor, observed], axis=1)


def strengths(keys, lengths=LENGTHS, *, subtract_floor=False):
    """RMS projections on the 14th principal axis of the uncentered keys."""
    batch, _, width = keys.shape
    scatter = np.zeros((batch, width, width))
    for n, k in enumerate(keys.transpose(1, 0, 2), 1):
        scatter += k[:, :, None]*k[:, None, :]
        if n in lengths:
            spectrum = np.linalg.eigvalsh(scatter)
            value = spectrum[:, -14]
            if subtract_floor:
                value = value - spectrum[:, -15]
            yield n, np.sqrt(np.maximum(value, 0)/n)[:, None]


def evaluate(keys, p, s, strength, dim, thresholds=THRESHOLDS):
    after, pooled = dimensions(keys)
    sq = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
    g = path_gate(sq, after)

    def risk(a):
        scaled = np.minimum(1., a*g)
        return (1 + scaled**2*p - 2*scaled*s).mean(axis=1, keepdims=True)

    base = risk(1.)
    fixed = risk(GAIN)
    adaptive = risk(multipliers(after, pooled)['adaptive'])
    limit = .8*(fixed-base) if dim == 15 else .0001
    rows = {}
    for threshold in thresholds:
        active = strength >= threshold
        loss = np.where(active, fixed, base)
        rows[threshold] = [active.mean(), loss.mean(), (loss-base).mean(),
                           (loss-fixed).mean(), (loss-adaptive).mean(),
                           (loss-base-limit).mean()]
    return rows


def trial(dim, seed, batch=64, *, amounts=NOISE, thresholds=THRESHOLDS, subtract_floor=False):
    rows = {}
    for old, new, clean in streams(dim, seed, batch):
        if old == new:
            continue
        for amount in amounts:
            keys = perturb(clean, seed, amount)
            axes = strengths(keys[:, 1:], subtract_floor=subtract_floor)
            for (n, p, s), (m, strength) in zip(prefixes(keys, LENGTHS), axes, strict=True):
                assert n == m
                scores = evaluate(keys[:, 1:n+1], p[:, 1:], s[:, 1:], strength, dim, thresholds)
                for threshold, values in scores.items():
                    rows.setdefault((amount, threshold), []).append(values)
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def run(out, seeds, dims):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'noise', 'threshold', *FIELDS, *[k+'_se' for k in FIELDS]])
    for dim in dims:
        trials = [trial(dim, seed) for seed in seeds]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])
        out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    if args.holdout:
        run(sys.stdout, range(32100, 32132), (15, 12, 10, 5, 13, 14))
    else:
        run(sys.stdout, range(32000, 32016), (15, 12, 10, 5))
