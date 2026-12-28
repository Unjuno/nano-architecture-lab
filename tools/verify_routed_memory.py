"""Replay the streaming J interface and reconstruct F for scoring only."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from marked_gate import LAGS, MARK, SIGMA
from route_timing import CELLS, TEST
from route_trace import sample
from routed_memory import RoutedMemory
from trace_read import WriteDirection, read, reorient


def trial(seeds):
    keys, values, noise = sample(seeds)
    n, steps, d = keys.shape
    p = values.shape[-1]
    panels = []
    for b, c in CELLS:
        memory = RoutedMemory(2*n, d, p)
        control = WriteDirection()
        beta = np.full(steps, c)
        beta[:MARK] = .5
        beta[MARK:MARK+2] = 1., b
        rows = []
        for t in range(steps):
            key = keys[:, t]
            settings = dict(alpha=.995, beta=beta[t], mark=t == MARK)
            control.push(key, **settings)
            query = t-MARK in LAGS
            jitter = SIGMA*noise[:, :, len(rows)] if query else None
            output = memory.step(np.tile(key, (2, 1)), values[:, :, t].reshape(2*n, p),
                                 **settings, query=query,
                                 noise=jitter.reshape(2*n, d, p) if query else None)
            if query:
                y = memory.state.reshape(2, n, d, p)+jitter
                f = reorient(y, control.direction, read(y, keys[:, MARK]))[0]
                j = output.output.reshape(2, n, p)
                losses = [np.sum((prediction-values[:, :, MARK])**2, axis=2).mean(0)
                          for prediction in (f, j)]
                rows.append(np.column_stack(losses))
        panels.append(np.stack(rows, 1))
    return np.stack(panels, 1)


def verify(root=ROOT):
    with (root / 'route_timing_pairs.csv').open() as handle:
        paired = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in paired], TEST)
    with (root / 'route_timing.csv').open() as handle:
        summary = {(r['scope'], r['metric']): [float(r['mean']), float(r['se'])]
                   for r in csv.DictReader(handle)}
    data = np.concatenate([trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)])
    maximum = 0.
    for i, (b, c) in enumerate(CELLS):
        panel = data[:, i]
        mean = panel.mean(1)
        name = f'b={b:.1f} c={c:.1f}'
        label = 'F_minus_J' if b == 1. else 'F_minus_T'
        expected = np.array([float(r[name+' '+label]) for r in paired])
        np.testing.assert_allclose(mean[:, 0]-mean[:, 1], expected, rtol=0., atol=1e-13)
        maximum = max(maximum, np.abs(mean[:, 0]-mean[:, 1]-expected).max())
        parts = [('all', mean), ('late', panel[:, 1:].mean(1)),
                 *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]
        for lag, rows in parts:
            actual = np.column_stack([rows.mean(0), rows.std(0, ddof=1)/np.sqrt(len(TEST))])
            archived = [summary[f'{name} lag={lag}', field] for field in ('F', 'J')]
            np.testing.assert_allclose(actual, archived, rtol=0., atol=1e-13)
    print(f'213 — {len(TEST)} streamed seeds across {len(CELLS)} conditions, '
          f'maximum paired discrepancy {maximum:.3g}.')


if __name__ == '__main__':
    verify()
