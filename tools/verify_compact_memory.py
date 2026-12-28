"""Check the key-free streaming reads against all four cells of experiment 207."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from energy_gate import TEST
from marked_gate import LAGS, MARK, SIGMA, sample, schedules
from predicted_memory import CompactMemory
from trace_gates import CASES, gate_schedule


def assess(memory, noise, key, target):
    """Only the external scorer uses the marked key to reconstruct the G control."""
    result = memory.recall(noise=noise)
    x = (key[:, None, :] @ (memory.state+noise))[:, 0]
    cap = np.linalg.norm(x, axis=1)
    ratio = np.divide(np.minimum(cap, result.length), result.length,
                      out=np.zeros_like(cap), where=result.length > 0)
    bounded = result.output*ratio[:, None]
    return np.column_stack([np.sum((result.output-target)**2, axis=1),
                            np.sum((bounded-target)**2, axis=1),
                            result.unit_limit, result.length > cap, result.absent])


def trial(seeds):
    key, corr, _, _ = schedules()
    keys, draws, noise = sample(seeds, key, corr)
    n, steps, dim = keys.shape
    width = draws.shape[-1]
    panel = []
    for _, a, b in CASES:
        alpha, beta = gate_schedule(a, b)
        memory = CompactMemory(2*n, dim, width)
        scores = []
        for t in range(steps):
            memory.write(np.tile(keys[:, t], (2, 1)), draws[:, :, t].reshape(2*n, width),
                         alpha=alpha[t], beta=beta[t], mark=t == MARK)
            if t-MARK in LAGS:
                jitter = SIGMA*noise[:, :, len(scores)].reshape(2*n, dim, width)
                records = assess(memory, jitter, np.tile(keys[:, MARK], (2, 1)),
                                 draws[:, :, MARK].reshape(2*n, width))
                scores.append(records.reshape(2, n, -1).mean(0))
        panel.append(np.stack(scores, 1))
    return np.stack(panel, 1)


def verify(root=ROOT):
    with (root / 'energy_gate_pairs.csv').open() as handle:
        paired = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in paired], TEST)
    with (root / 'energy_gate.csv').open() as handle:
        summary = {(r['scope'], r['metric']): [float(r['mean']), float(r['se'])]
                   for r in csv.DictReader(handle)}
    data = np.concatenate([trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)])
    fields = ('R_capped', 'R_gated', 'R_unit_limit', 'R_raw_limit', 'R_absent')
    maximum = 0.
    for j, (name, _, _) in enumerate(CASES):
        panel = data[:, j]
        mean = panel.mean(1)
        expected = np.array([float(r[name+'_gated_minus_capped_R']) for r in paired])
        np.testing.assert_allclose(mean[:, 1]-mean[:, 0], expected, rtol=0., atol=1e-13)
        maximum = max(maximum, np.abs(mean[:, 1]-mean[:, 0]-expected).max())
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            actual = np.column_stack([rows.mean(0), rows.std(0, ddof=1)/np.sqrt(len(TEST))])
            archived = [summary[f'{name} lag={lag}', f] for f in fields]
            np.testing.assert_allclose(actual, archived, rtol=0., atol=1e-13)
    print(f'207 — {len(TEST)} streamed seeds across {len(CASES)} conditions, '
          f'maximum paired discrepancy {maximum:.3g}.')


if __name__ == '__main__':
    verify()
