"""Compare the streaming implementation to experiment 204 on every seed and delay."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from examples.predicted_recall import run
from innovation_trace import TEST, trial


def verify():
    with (ROOT / 'innovation_trace_pairs.csv').open() as handle:
        records = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in records], TEST)
    largest = 0.
    scores = []
    for start in range(0, len(TEST), 128):
        seeds = TEST[start:start+128]
        actual = run(seeds)[..., 1]
        comparison, _ = trial(seeds)
        np.testing.assert_allclose(actual, comparison[..., 2], atol=1e-13, rtol=0.)
        largest = max(largest, abs(actual-comparison[..., 2]).max())
        scores.extend((comparison[..., 0]-actual).mean(1))
    np.testing.assert_allclose(scores, [float(r['write_minus_predicted']) for r in records],
                               rtol=0., atol=1e-13)
    print(f'204 — {len(TEST)} streamed seeds, maximum absolute discrepancy {largest:.3g}.')


if __name__ == '__main__':
    verify()
