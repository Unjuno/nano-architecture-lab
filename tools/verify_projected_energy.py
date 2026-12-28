"""Check the streaming projected read, including both noise levels, for all of 226."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from marked_gate import MARK
from projected_energy import ProjectedEnergyMemory
from projection_energy import LAGS, REGIMES, SIGMAS, TEST
from term_retention import inputs
from variable_write import schedule


def streamed(seeds):
    keys, values, noise = inputs(seeds)
    n, steps, d = keys.shape
    width = values.shape[-1]
    anchor = np.tile(keys[:, MARK], (4, 1))
    truth = np.tile(values[:, :, MARK].reshape(2*n, width), (2, 1))
    panels = []
    for law in REGIMES:
        memory = ProjectedEnergyMemory(4*n, d, width)
        gates = schedule(seeds, law)
        meas = []
        for j in range(steps):
            lag = j-MARK
            query = lag in LAGS
            perturbation = None
            if query:
                perturbation = np.concatenate([s*noise[:, :, len(meas)].reshape(2*n, d, width)
                                               for s in SIGMAS])
            rate = np.tile(gates[:, lag-1], 4) if lag > 0 else 1. if not lag else .5
            value = np.tile(values[:, :, j].reshape(2*n, width), (2, 1))
            result = memory.step(np.tile(keys[:, j], (4, 1)), value, alpha=.995, beta=rate,
                                 mark=not lag, query=query, noise=perturbation)
            if query:
                if result.absent.any():
                    raise ArithmeticError('unexpected absent stream')
                raw = (anchor[:, None] @ (memory.state+perturbation))[:, 0]
                b = result.output
                c = b*(np.linalg.norm(raw, axis=1)/result.length)[:, None]
                losses = np.stack([((b-truth)**2).sum(1), ((c-truth)**2).sum(1), result.length], -1)
                meas.append(losses.reshape(2, 2, n, 3).mean(1).swapaxes(0, 1))
        panels.append(np.stack(meas, 2))
    return np.stack(panels, 1)


def verify(directory=ROOT):
    with (directory/'projection_energy_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    np.testing.assert_array_equal(TEST, [int(r['seed']) for r in pairs])
    with (directory/'projection_energy.csv').open() as handle:
        table = {(row['scope'], row['metric']): [float(row[k]) for k in ('mean', 'se')]
                 for row in csv.DictReader(handle)}
    batches = []
    for i in range(0, len(TEST), 128):
        batches.append(streamed(TEST[i:i+128]))
        if len(batches) % 4 == 0:
            print(i+128, 'streamed seeds', flush=True)
    data = np.concatenate(batches)
    maximum = 0.
    for i, law in enumerate(REGIMES):
        for j, sigma in enumerate(SIGMAS):
            prefix = f'{law} sigma={sigma:.2f}'
            cell = data[:, i, j]
            for t, lag in enumerate(LAGS):
                for k, field in enumerate(('B', 'C', 'length_B')):
                    v = cell[:, t, k]
                    np.testing.assert_allclose([v.mean(), v.std(ddof=1)/np.sqrt(len(v))],
                                               table[prefix+f' lag={lag}', field], atol=1e-13, rtol=0.)
            for w, indices in [('dense', np.arange(8)), ('sparse', [0, 7, 8, 9])]:
                x = cell[:, indices].mean(1)
                y = np.array([float(row[prefix+f' {w} C_minus_B']) for row in pairs])
                np.testing.assert_allclose(x[:, 1]-x[:, 0], y, atol=1e-13, rtol=0.)
                maximum = max(maximum, np.max(abs(y-(x[:, 1]-x[:, 0]))))
    print(f'226 — checked all {len(TEST)} seeds, maximum paired stream discrepancy {maximum:.3g}.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
