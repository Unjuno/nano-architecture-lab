"""Test position-conditioned gain vetoes against within-context permutations."""
import csv
import sys

import numpy as np

from local_veto import (CASES, MIN_COUNT, RHOS, SEEDS, STRESS, changes, collect, context,
                        fit, histogram, policies, proposals, read_scales, read_tables)

TEST = range(49000, 49128)


def calibrate(x, levels):
    regular = x[:, :2*len(CASES)]
    _, delta, gain = changes(regular, levels, all_records=True)
    chosen = proposals(gain)
    code = regular[..., 0].astype(int)
    group = np.arange(code.shape[-1])//4
    index = context(code)+125*group
    bands = histogram(index[chosen], delta[chosen], 7*125).reshape(7, 125, 3)
    return fit(x, levels, pooled=True), bands


def decisions(code, tables):
    pooled, bands = tables
    local = policies(code, pooled)['local']
    stats = bands[np.arange(code.shape[-1])//4, context(code)]
    use = stats[..., 0] >= MIN_COUNT
    return local, np.where(use, stats[..., 1] < 0, local)


def export(out, tables):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['band', 'left', 'center', 'right', 'count', 'loss_sum', 'improved'])
    for i, band in enumerate(tables[1]):
        for j, (n, loss, good) in enumerate(band):
            if n:
                writer.writerow([i+1, j//25, (j//5)%5, j%5, int(n), loss, int(good)])


FIELDS = ('proposed', 'local_accept', 'band_accept', 'switched', 'local_vs_base',
          'band_vs_base', 'vs_local', 'vs_permuted', 'correct_delta', 'vs_all')


def statistics(x, levels, tables, all_records):
    """Return per-seed totals by direction, with per-context margins for permutations."""
    _, delta, gain = changes(x, levels, all_records=all_records)
    proposed = proposals(gain)
    code = x[..., 0].astype(int)
    local, band = decisions(code, tables)
    # Each seed contributes eight records per condition and direction.
    size = x.shape[2]
    base = np.where(proposed, delta, 0.)
    local_loss = local*base
    band_loss = band*base
    correct = (band == (delta < 0)).astype(int)-(local == (delta < 0)).astype(int)
    y = np.stack([proposed, proposed & local, proposed & band, proposed & (local != band),
                  local_loss, band_loss, band_loss-local_loss, band_loss,
                  proposed*correct, band_loss-base], axis=-1).sum((2, 3))
    # Keep separate histograms for each condition, starting sign and seed.
    n, groups = x.shape[:2]
    index = (np.arange(n*groups).reshape(n, groups, 1, 1)*125+context(code))[proposed]
    def counts(value):
        return np.bincount(index, weights=value[proposed], minlength=n*groups*125).reshape(n, groups, 125)
    hist = np.stack([counts(proposed), counts(band), counts(delta)], axis=-1)
    return y, hist, size


def estimates(y, hist, size):
    """Full estimate and leave-one-seed-out replicates, recomputing all group means."""
    def totals(a):
        total = a.sum(0, keepdims=True)
        return np.concatenate([total, total-a])
    result = totals(y)
    n, accepted, loss = np.moveaxis(totals(hist), -1, 0)
    # Permuting band labels preserves the acceptance count for each triplet.
    result[..., FIELDS.index('vs_permuted')] -= (accepted*loss/np.maximum(n, 1)).sum(-1)
    result[0] /= size*len(y)
    result[1:] /= size*(len(y)-1)
    paired = result.reshape(len(result), -1, 2, len(FIELDS)).mean(2)
    return np.concatenate([paired, paired[:, :len(CASES)].mean(1, keepdims=True)], axis=1)


def report(out, samples, levels, tables):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'scope', 'schedule', 'before', 'after', 'offset', *FIELDS,
                     *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for rho, x in zip(RHOS, samples, strict=True):
        if rho == RHOS[0]:
            codes = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(x[..., 0], codes)
        for scope in ('actual', 'expanded'):
            result = estimates(*statistics(x, levels, tables, scope == 'expanded'))
            loo = result[1:]
            se = loo.std(0)*np.sqrt(len(loo)-1)
            for label, row in zip(labels, np.column_stack([result[0], se]), strict=True):
                writer.writerow([rho, scope, *label, *[f'{v:.10g}' for v in row]])


def reversals(train, test):
    """Compare distinct bands of the same triplet with support in both samples."""
    for j in range(train.shape[1]):
        supported = (train[:, j, 0] >= MIN_COUNT) & (test[:, j, 0] >= MIN_COUNT)
        a = np.sign(train[supported, j, 1])
        b = np.sign(test[supported, j, 1])
        pairs = (a[:, None] < 0) & (a[None, :] > 0)
        if not pairs.any():
            continue
        hit = ((b[:, None] < 0) & (b[None, :] > 0) & pairs).sum()
        reverse = ((b[:, None] > 0) & (b[None, :] < 0) & pairs).sum()
        # Expected ordered hits under uniform reassignment of test signs to bands.
        expected = pairs.sum()*(b < 0).sum()*(b > 0).sum()/(len(b)*(len(b)-1))
        yield j, len(b), pairs.sum(), hit, reverse, expected


def reversal_report(out, samples, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['train_rho', 'test_rho', 'left', 'center', 'right', 'bands', 'pairs', 'replicated',
                     'reversed', 'expected_replicated'])
    for rho, x in zip(RHOS, samples, strict=True):
        _, test = calibrate(x, levels)
        for train_rho, tables in training.items():
            for j, *stats in reversals(tables[1], test):
                writer.writerow([train_rho, rho, j//25, (j//5)%5, j%5, *stats])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    tables = calibrate(collect(.98, SEEDS, scales), levels)
    with open(sys.argv[2], 'w') as stream:
        export(stream, tables)
    samples = [collect(rho, TEST, scales) for rho in RHOS]
    report(sys.stdout, samples, levels, tables)
    with open(sys.argv[3], 'w') as stream:
        training = {.98: tables, .93: calibrate(collect(.93, SEEDS, scales), levels)}
        reversal_report(stream, samples, levels, training)
