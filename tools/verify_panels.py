"""Check paired seed contrasts and full panels of descriptive statistics."""
import csv

import numpy as np

if __package__:
    from .verify_seed_report import verify as intervals
else:
    from verify_seed_report import verify as intervals


def verify(path, experiment, seeds, expected, description, *, tolerance=5e-12):
    """Use independently computed values and explicit labels for both tables."""
    with path.with_name(path.stem+'_pairs.csv').open() as handle:
        table = csv.reader(handle)
        header = next(table)
        if header != ['seed', *expected]:
            raise ValueError('wrong seed or contrast labels')
        values = np.array([list(map(float, row)) for row in table])
    np.testing.assert_array_equal(values[:, 0], seeds)
    predicted = np.column_stack(list(expected.values()))
    np.testing.assert_allclose(values[:, 1:], predicted, atol=tolerance, rtol=0.)
    maximum = abs(values[:, 1:]-predicted).max()
    del values, predicted
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['scope'] != 'primary']
    if [(r['scope'], r['metric']) for r in rows] != list(description):
        raise ValueError('wrong descriptive labels')
    actual = np.array([[float(r['mean']), float(r['se'])] for r in rows])
    stats = [[x.mean(), x.std(ddof=1)/np.sqrt(len(seeds))] for x in description.values()]
    np.testing.assert_allclose(actual, stats, atol=tolerance, rtol=0.)
    print(f'{experiment} — verified {len(seeds)} seeds and {len(rows)} descriptive rows, '
          f'maximum paired discrepancy {maximum:.3g}.', flush=True)
    intervals(path, experiment)
