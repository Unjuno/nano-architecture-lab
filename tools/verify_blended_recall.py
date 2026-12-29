"""Check experiment 230's calibrated stream on all held-out five-rate sequences."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from examples.blended_recall import run, load, TEST, SIGMAS


def verify(folder=ROOT):
    weights = load(folder/'blend_reference.csv')
    if len(weights) != 110:
        raise ValueError('incomplete weight table')
    with (folder/'blend_energy.csv').open() as handle:
        scores = {(r['scope'], r['metric']): [float(r[k]) for k in ('mean', 'se')]
                  for r in csv.DictReader(handle)}
    with (folder/'blend_energy_pairs.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in rows], TEST)
    chunks = []
    for i in range(0, len(TEST), 128):
        chunks.append(run(TEST[i:i+128], weights))
        if len(chunks) % 4 == 0:
            print(i+128, 'streamed seeds', flush=True)
    x = np.concatenate(chunks)
    maximum = 0.
    for j, level in enumerate(SIGMAS):
        for name, idx in [('all', range(10)), ('sparse', [0, 7, 8, 9]), ('dense', range(8))]:
            tag = f'five sigma={level:.2f} {name}'
            y = np.take(x[:, j], idx, axis=1).mean(1)
            for column, key in zip(y.T, ('B', 'G', 'H', 'weight_G', 'weight_H'), strict=True):
                ref = [column.mean(), column.std(ddof=1)/np.sqrt(len(TEST))]
                np.testing.assert_allclose(ref, scores[tag, key], atol=1.e-13, rtol=0.)
            if name != 'dense':
                for left, right in [(0, 1), (0, 2), (1, 2)]:
                    key = f"{tag} {'BGH'[left]}_minus_{'BGH'[right]}"
                    expected = np.array([float(r[key]) for r in rows])
                    diff = y[:, left]-y[:, right]
                    maximum = max(maximum, np.max(abs(diff-expected)))
                    np.testing.assert_allclose(diff, expected, atol=1.e-13, rtol=0.)
    print(f'230 — streamed {len(TEST)} five-rate test seeds, maximum paired discrepancy {maximum:.3g}.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
