"""Check every streamed C and J readout in experiment 224 against archived differences."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from marked_gate import DIM, MARK, SIGMA
from routed_memory import ProjectedMemory, RoutedMemory
from term_retention import LAGS, inputs
from variable_write import REGIMES, TEST, schedule


def trial(seeds):
    keys, values, noise = inputs(seeds)
    n, steps, d = keys.shape
    count = 2*n
    target = values[:, :, MARK].reshape(count, DIM)
    groups = []
    for name in REGIMES:
        gates = schedule(seeds, name)
        memories = (ProjectedMemory(count, d, DIM), RoutedMemory(count, d, DIM))
        readings = []
        for i in range(steps):
            lag = i-MARK
            rate = np.tile(gates[:, lag-1], 2) if lag > 0 else 1. if lag == 0 else .5
            key = np.tile(keys[:, i], (2, 1))
            value = values[:, :, i].reshape(count, DIM)
            query = lag in LAGS
            perturb = None
            if query:
                perturb = SIGMA*noise[:, :, len(readings)].reshape(count, d, DIM)
            pair = [m.step(key, value, alpha=.995, beta=rate, mark=lag == 0,
                           query=query, noise=perturb) for m in memories]
            if query:
                if any(result.fallback.any() for result in pair):
                    raise ArithmeticError('unexpected zero proposal')
                errors = [((result.output-target)**2).sum(1).reshape(2, n).mean(0)
                          for result in pair]
                readings.append(np.column_stack(errors))
        groups.append(np.stack(readings, 1))
    return np.stack(groups, 1)


def verify(folder=ROOT):
    with (folder/'variable_write_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    np.testing.assert_array_equal(TEST, [int(r['seed']) for r in pairs])
    with (folder/'variable_write.csv').open() as handle:
        table = {(r['scope'], r['metric']): [float(r[k]) for k in ('mean', 'se')]
                 for r in csv.DictReader(handle)}
    chunks = []
    for start in range(0, len(TEST), 128):
        chunks.append(trial(TEST[start:start+128]))
        if len(chunks) % 4 == 0:
            print(start+128, 'streamed seeds', flush=True)
    data = np.concatenate(chunks)
    maximum = 0.
    for i, name in enumerate(REGIMES):
        for j, lag in enumerate(LAGS):
            for m, method in enumerate('CJ'):
                x = data[:, i, j, m]
                stats = x.mean(), x.std(ddof=1)/np.sqrt(len(x))
                np.testing.assert_allclose(stats, table[f'{name} lag={lag}', method],
                                           atol=1e-13, rtol=0.)
        if name in ('weak', 'full'):
            continue
        for window, indices in [('dense', np.arange(8)), ('sparse', [0, 7, 8, 9])]:
            mean = data[:, i][:, indices].mean(1)
            col = np.array([float(r[f'{name} {window} J_minus_C']) for r in pairs])
            np.testing.assert_allclose(col, mean[:, 1]-mean[:, 0], rtol=0., atol=1e-13)
            maximum = max(maximum, np.max(abs(col-(mean[:, 1]-mean[:, 0]))))
    print(f'224 — streamed {len(data)} seeds, {len(REGIMES)} regimes and {len(LAGS)} lags, '
          f'maximum paired discrepancy {maximum:.3g}.')


if __name__ == '__main__':
    verify()
