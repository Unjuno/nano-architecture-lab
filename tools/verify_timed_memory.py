"""Compare streamed outputs and the unmodified control to the archived 216 panels."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from examples.timed_recall import stream
from marked_gate import LAGS, MARK, sample, schedules
from energy_read import compact_read
from projection_limit import SIGMAS
from timed_compare import TEST
from trace_gates import CASES


def trial(seeds):
    key, corr, _, _ = schedules()
    inputs = sample(seeds, key, corr)
    truth = inputs[1][:, :, MARK]
    records = []
    for _, alpha, beta in CASES:
        rows = []
        for memory, result, perturbation in stream(inputs, alpha, beta):
            # Both readouts use this same state and trace. Only the scorer has the target.
            standard = compact_read(memory.state+perturbation, memory.trace.direction)
            scores = [np.sum((x.output.reshape(truth.shape)-truth)**2, axis=-1).mean(0)
                      for x in (standard, result)]
            rows.append(np.column_stack(scores))
        panel = np.stack(rows, 1).reshape(len(seeds), len(LAGS), len(SIGMAS), 2)
        records.append(panel.swapaxes(1, 2))
    return np.stack(records, 1)


def verify(folder=ROOT):
    with (folder / 'timed_compare.csv').open() as handle:
        summary = {(r['scope'], r['metric']): [float(r['mean']), float(r['se'])]
                   for r in csv.DictReader(handle)}
    with (folder / 'timed_compare_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in pairs], TEST)
    batches = []
    for start in range(0, len(TEST), 128):
        batches.append(trial(TEST[start:start+128]))
        if len(batches) % 16 == 0:
            print(start+128, 'streamed seeds', flush=True)
    data = np.concatenate(batches)
    maximum = 0.
    for i, (name, _, _) in enumerate(CASES):
        for j, sigma in enumerate(SIGMAS):
            label = f'{name} sigma={sigma:.2f}'
            panel = data[:, i, j]
            mean = panel.mean(1)
            expected = np.array([float(r[label+' E_minus_Q']) for r in pairs])
            np.testing.assert_allclose(mean[:, 0]-mean[:, 1], expected, atol=1e-13, rtol=0.)
            maximum = max(maximum, abs(mean[:, 0]-mean[:, 1]-expected).max())
            for lag, rows in [('all', mean), *zip(LAGS, panel.swapaxes(0, 1), strict=True)]:
                stats = np.column_stack([rows.mean(0), rows.std(0, ddof=1)/np.sqrt(len(rows))])
                archived = [summary[f'{label} lag={lag}', k] for k in ('E', 'Q')]
                np.testing.assert_allclose(stats, archived, atol=1e-13, rtol=0.)
    print(f'216 — checked {len(TEST)*len(CASES)*len(SIGMAS)} streamed differences, '
          f'maximum discrepancy {maximum:.3g}.')


if __name__ == '__main__':
    verify()
