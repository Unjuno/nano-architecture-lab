"""Experiment 210. Commit to a read direction at the first post-mark write."""
import csv
import sys

import numpy as np

from correlated_power import chain
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_read import WriteDirection, dot, read, reorient

TEST = range(806400, 839168)
WRITES = (.5, 1.)
EDGES = (0., .20, .665, 1.)
FIELDS = ('write', 'predicted', 'key_rule', 'sign_rule', 'swap', 'key_uses_r',
          'sign_uses_r', 'sign_changes_choice', 'exchange_changes_choice', 'max_error')


def sample(seeds):
    key, value, _, _ = schedules()
    a, c = np.stack([np.random.default_rng([s, 210, 0]).uniform([0., -.8], [1., .8])
                     for s in seeds]).T

    def generate(stream, schedule, incoming):
        edges = np.tile(schedule[1:], (len(seeds), 1))
        edges[:, MARK] = incoming
        return chain(innovations(seeds, stream, (LENGTH, DIM)), edges)

    keys = generate(0, key, a)
    values = np.stack([generate(i, value, c) for i in (1, 2)])
    noise = np.stack([innovations(seeds, i, (len(LAGS), DIM, DIM))
                      for i in (3, 4)])/np.sqrt(DIM)
    return keys, values, noise


def decisions(alignment, proxy):
    """Use only information available at the write. The second axis indexes sequences."""
    key_rule = np.broadcast_to(alignment >= EDGES[2], proxy.shape)
    sign_rule = key_rule | ((alignment >= EDGES[1]) & (proxy < 0))
    return key_rule, sign_rule


def select(trace, marked_key, choose_prediction):
    """For beta_mark=1, resetting to (k_mark, 0) yields F at all future times."""
    if trace.direction is None or not (trace.product == 1.).all():
        raise ValueError('selection must happen directly after the mark')
    use_f = ~np.asarray(choose_prediction, dtype=bool)
    trace.vector[use_f] = marked_key[use_f]
    trace.product[use_f] = 0.


def replay(keys, values, noise, beta_after):
    n, length, dim = keys.shape
    width = values.shape[-1]
    write = WriteDirection()
    predicted, key_rule, sign_rule = [SingleTrace(2*n, dim) for _ in range(3)]
    state = np.zeros((2*n, dim, width))
    panel = []
    for t in range(length):
        k = keys[:, t]
        tiled = np.tile(k, (2, 1))
        v = values[:, :, t].reshape(2*n, width)
        beta = beta_after if t > MARK else (1. if t == MARK else .5)
        state, before = write_with_prediction(state, tiled, v, alpha=.995, beta=beta)
        proxy = prediction_cosine(v, before)
        controls = dict(mark=t == MARK, alpha=.995, beta=beta)
        if t == MARK:
            anchor = k.copy()
        if t == MARK+1:
            align = dot(anchor, k)
            s, d = decisions(align, proxy.reshape(2, n))
            for trace, choose in ((key_rule, s), (sign_rule, d)):
                select(trace, np.tile(anchor, (2, 1)), choose.ravel())
            flags = [s, d, s != d, d != d[::-1]]
        write.push(k, **controls)
        for trace in (predicted, key_rule, sign_rule):
            trace.push(tiled, corr=proxy, **controls)
        if t-MARK in LAGS:
            y = state.reshape(2, n, dim, width)+SIGMA*noise[:, :, len(panel)]
            raw = read(y, anchor)
            f, _ = reorient(y, write.direction, raw)
            r, first, second = [reorient(y, q.direction.reshape(2, n, dim), raw)[0]
                                for q in (predicted, key_rule, sign_rule)]
            discrepancy = np.zeros(n)
            for mask, chosen in ((s, first), (d, second)):
                gap = abs(chosen-np.where(mask[..., None], r, f)).max(axis=(0, 2))
                discrepancy = np.maximum(discrepancy, gap)
            if not (discrepancy <= 1e-12).all():
                raise ArithmeticError('routing mismatch')
            swap = np.where(d[::-1, :, None], r, f)
            target = values[:, :, MARK]
            losses = [dot(z-target, z-target) for z in (f, r, first, second, swap)]
            panel.append(np.column_stack([*(x.mean(0) for x in losses+flags), discrepancy]))
    return np.stack(panel, 1)


def trial(seeds):
    keys, values, noise = sample(seeds)
    alignment = dot(keys[:, MARK], keys[:, MARK+1])
    return np.stack([replay(keys, values, noise, beta) for beta in WRITES], 1), alignment


def metrics(data):
    if data.shape[1:] != (len(WRITES), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete route data')
    primary, descriptive = {}, {}
    for i, beta in enumerate(WRITES):
        panel = data[:, i]
        mean = panel.mean(1)
        f, r, s, t, x = mean.T[:5]
        label = f'beta={beta:.1f}'
        for name, diff in [('F_minus_S', f-s), ('R_minus_S', r-s), ('F_minus_T', f-t),
                           ('R_minus_T', r-t), ('S_minus_T', s-t), ('X_minus_T', x-t)]:
            primary[f'{label} {name}'] = diff
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for field, column in zip(FIELDS, rows.T, strict=True):
                descriptive[f'{label} lag={lag}', field] = column
    return primary, descriptive


def ranges(out, data, alignment):
    if alignment.shape != (len(data),) or not np.all((alignment >= 0.) & (alignment < 1.)):
        raise ValueError('expected one alignment per path in [0, 1)')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['beta', 'lower', 'upper', 'seeds', *FIELDS[:-1]])
    for i, beta in enumerate(WRITES):
        mean = data[:, i, :, :-1].mean(1)
        for low, high in zip(EDGES[:-1], EDGES[1:], strict=True):
            selected = (alignment >= low) & (alignment < high)
            if not selected.any():
                raise ValueError('empty interval')
            writer.writerow([beta, low, high, selected.sum(), *mean[selected].mean(0)])


if __name__ == '__main__':
    batches = [trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)]
    data, alignment = [np.concatenate(items) for items in zip(*batches, strict=True)]
    print('maximum component discrepancy', data[..., -1].max(), file=sys.stderr)
    with (open(sys.argv[1], 'w', newline='') as pairs, open(sys.argv[2], 'w', newline='') as bins):
        ranges(bins, data, alignment)
        report(sys.stdout, pairs, TEST, *metrics(data), rng_seed=210)
