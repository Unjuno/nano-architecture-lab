"""Negative control for the association of dimension estimates with correction loss."""
import csv
import sys

import numpy as np

from blend_power import METHODS, examples, weights


def control(terms, w):
    """Compare assigned weights to the exact mean over all within-batch permutations."""
    _, b, a = terms.T
    assigned = np.mean(w*(b + a*w))
    permuted = w.mean()*b.mean() + (w*w).mean()*a.mean()
    constant = w.mean()*b.mean() + w.mean()**2*a.mean()
    return np.array([w.mean(), assigned, permuted, constant,
                     assigned-permuted, permuted-constant])


def run(out, source):
    models = {r['method']: tuple(float(r[k]) for k in ('pooled', 'low', 'high'))
              for r in csv.DictReader(source)}
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'method', 'policy', 'weight', 'assigned_delta',
                     'permuted_delta', 'constant_delta', 'selection', 'dispersion',
                     'selection_se', 'dispersion_se'])
    for dim in (5, 10, 15):
        records = {(m, p): [] for m in METHODS for p in ('split', 'smooth')}
        for seed in range(29920, 29984):
            batch = {key: [] for key in records}
            for key, d, terms in examples(dim, seed):
                method = key[-1]
                rules = weights(d, models[method])
                for policy in ('split', 'smooth'):
                    batch[method, policy].append(control(terms, rules[policy]))
            for key, values in batch.items():
                records[key].append(np.mean(values, axis=0))
        for key, values in records.items():
            x = np.array(values)
            stats = [*x.mean(0), *(x[:, -2:].std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{x:.10g}' for x in stats]])


if __name__ == '__main__':
    with open('blend_weights.csv') as source:
        run(sys.stdout, source)
