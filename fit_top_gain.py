"""Train the top gain with fixed routing and compare against two uniform controls."""
import csv
import io
import sys

import numpy as np

from fitted_gain import train as fit
from selective_boost import (AGES, BLOCK, BOOST, COUNT, PATTERNS, RHOS, TEST as TRAIN,
                             bounded_loss, decisions, fixed_gain, moments, run, summarize)

TEST = range(128000, 132096)
PRIMARY = ('vs_125', 'vs_uniform')
METRICS = (*PRIMARY, 'active', 'retained', 'top', 'vs_refit', 'vs_four', 'vs_shuffle',
           'refit_vs_uniform', 'top_lower', 'top_upper', 'top_clipped', 'uniform_clipped',
           'refit_clipped', 'clipped_vs_125', 'unclipped_vs_125', 'benefit', 'cost',
           'top_slope', 'refit_slope', 'vs_extrapolation', 'vs_refit_top', 'vs_refit_reduced')


def train(out, records, scale):
    if sum(n for n, _ in records) != len(TRAIN):
        raise ValueError('incomplete training sample')

    def top(p, c):
        return fixed_gain(p, c, scale) == scale

    def retained(p, c):
        return p+scale*c < 0

    writer = csv.writer(out, lineterminator='\n')
    gains = []
    for name, selector in [('top', top), ('retained', retained)]:
        buf = io.StringIO()
        gains.append(fit(buf, records, selector))
        rows = csv.reader(io.StringIO(buf.getvalue()))
        header = next(rows)
        if name == 'top':
            writer.writerow(['group', *header])
        writer.writerows([name, *row] for row in rows)
    return tuple(gains)


def compare(groups, pred, curvature, *terms, scale, gains):
    high, uniform = gains
    _, retained, _, base = decisions(pred, curvature, *terms, scale=scale)
    top = fixed_gain(pred, curvature, scale) == scale
    reduced = retained & ~top
    low = bounded_loss(.875*scale, *terms)[0]
    previous = bounded_loss(BOOST*scale, *terms)[0]
    full, slope, lower, upper = bounded_loss(high, *terms)
    refit, refit_slope, refit_lower, refit_upper = bounded_loss(uniform, *terms)
    clipped = lower | upper
    delta = top*(full-previous)
    vs_uniform = reduced*(low-full)
    vs_refit_top = top*(full-refit)
    vs_refit_reduced = reduced*(low-refit)
    rate, _ = moments(top.astype(float), retained, groups)
    # Diagnostic only: how much does the unconstrained quadratic miss?
    w, u, d, a, b = terms
    extrapolation = (w*high*d*((2*u+high*d)*a-2*b)).sum(-1)
    return np.stack([delta, vs_uniform, np.ones_like(pred), retained, top,
                     vs_refit_top+vs_refit_reduced, top*(full-base),
                     (top-retained*rate)*(full-low), retained*(refit-full),
                     top & lower, top & upper, top & clipped, retained & clipped,
                     retained & (refit_lower | refit_upper), clipped*delta, ~clipped*delta,
                     np.maximum(-delta, 0.), np.maximum(delta, 0.), top*slope,
                     retained*refit_slope, top*(full-extrapolation), vs_refit_top,
                     vs_refit_reduced], axis=-1).mean(0)


def aggregate(n, record, scale, gains):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        groups = dest[:, 0]*len(PATTERNS)+dest[:, 2]
        values = compare(groups, *terms, scale=scale, gains=gains)
        np.add.at(result, (dest[:, 0], dest[:, 2]), values)
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale, gains):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = np.concatenate([aggregate(n, r, scale, gains) for n, r in records])
    summarize(out, data, metrics=METRICS, primary_metrics=PRIMARY)


def experiment(out, records, scale):
    # The runner starts a fresh dataset batch every BLOCK seeds.
    boundary = np.cumsum([n for n, _ in records])
    split, = np.flatnonzero(boundary == len(TRAIN))
    with open(sys.argv[4], 'w') as stream:
        gains = train(stream, records[:split+1], scale)
    report(out, records[split+1:], scale, gains)


if __name__ == '__main__':
    run([*TRAIN, *TEST], experiment, batch_size=BLOCK)
