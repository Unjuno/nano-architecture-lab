"""Replicate the two gain contrasts on 4096 new seeds with paired uncertainty."""
import csv

import numpy as np

import fixed_reduction as fixed
import retained_gain as individual
from rescore_gain import PATTERNS, contrasts, run

TEST = range(102200, 106296)
BLOCK = 1024
PRIMARY = ('individual_vs_fixed', 'individual_vs_full')
METRICS = (*PRIMARY, 'fixed_vs_full', 'active', 'retained', 'reduced',
           'individual_vs_mean', 'individual_vs_shuffle', 'selection', 'fixed_vs_random',
           'predicted_vs_fixed', 'residual_vs_fixed', 'predicted_vs_full', 'residual_vs_full',
           'benefit_vs_full', 'cost_vs_full')


def paired(n, record, scale):
    """Use the frozen 118 and 119 implementations on the identical draws."""
    a = individual.aggregate(n, record, scale)
    b = fixed.aggregate(n, record, scale)

    def left(k):
        return a[..., individual.METRICS.index(k)]

    def right(k):
        return b[..., fixed.METRICS.index(k)]

    for field in ('active', 'retained', 'reduced'):
        np.testing.assert_array_equal(left(field), right(field))
    np.testing.assert_allclose(left('vs_117'), right('individual_vs_117'), atol=1e-18)
    vs_fixed = -right('vs_118')
    vs_full = left('vs_117')
    np.testing.assert_allclose(vs_full, vs_fixed+right('vs_117'), atol=1e-18)
    predicted = -right('predicted_vs_118')
    return np.stack([vs_fixed, vs_full, right('vs_117'), left('active'), left('retained'),
                     left('reduced'), left('vs_mean'), left('vs_shuffle_reduced'),
                     left('shuffle_reduced_vs_retained'), right('vs_random'),
                     predicted, vs_fixed-predicted, left('predicted_vs_117'),
                     left('actual_minus_predicted'), left('benefit'), left('cost')], axis=-1)


def bootstrap(values, primary, draws=20000, batch=256):
    """Paired percentile intervals and a joint band using fixed original standard errors."""
    n = len(values)
    center = values.mean(0)
    se = values.std(0, ddof=1)/np.sqrt(n)
    if np.any(se[primary] <= 0):
        raise ValueError('primary contrasts need variation between seeds')
    rng = np.random.default_rng(70506)
    prob = np.full(n, 1/n)
    boot = np.empty((draws, values.shape[1]))
    for start in range(0, draws, batch):
        chunk = boot[start:start+batch]
        counts = rng.multinomial(n, prob, size=len(chunk))
        chunk[:] = counts @ values/n
    deviations = (boot[:, primary]-center[primary])/se[primary]
    critical = np.quantile(np.max(abs(deviations), axis=1), .95)
    return se, np.quantile(boot, [.025, .975], axis=0), critical


def summarize(out, data, draws=20000, *, metrics=METRICS, primary_metrics=PRIMARY,
              primary_patterns=PATTERNS):
    labels = [(p, k) for p in (*PATTERNS, 'pulse_minus_step') for k in metrics]
    primary = np.array([p in primary_patterns and k in primary_metrics for p, k in labels])
    values = contrasts(data).reshape(len(data), -1)
    se, (lo, hi), critical = bootstrap(values, primary, draws)
    quarters = [block.mean(0) for block in np.array_split(values, 4)]
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pattern', 'metric', 'mean', 'se', 'lower', 'upper', 'joint_lower',
                     'joint_upper', 'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    for i, (label, mean) in enumerate(zip(labels, values.mean(0), strict=True)):
        radius = critical*se[i]
        joint = (mean-radius, mean+radius) if primary[i] else ('', '')
        writer.writerow([*label, mean, se[i], lo[i], hi[i], *joint, *(q[i] for q in quarters)])


def report(out, records, scale):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected all 4096 evaluation seeds')
    summarize(out, np.concatenate([paired(n, r, scale) for n, r in records]))


if __name__ == '__main__':
    run(TEST, report, batch_size=BLOCK)
