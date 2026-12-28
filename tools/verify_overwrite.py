"""Verify 205 with full state updates and an independent normalized-output calculation."""
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_seed_report import verify as intervals
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.verify_seed_report import verify as intervals

from lab import step
from overwrite_stability import inputs
from single_trace import SingleTrace

ROOT = Path(__file__).resolve().parents[1]


def trial(seeds):
    k, basis, values, noise = inputs(seeds)
    # Form the orthogonal input from its original draw for a check of the overwrite geometry.
    g, x = np.array([np.random.default_rng([s, 205, 0]).standard_normal((2, 16))
                     for s in seeds]).transpose(1, 0, 2)
    np.testing.assert_allclose(k, g/np.linalg.norm(g, axis=-1, keepdims=True), atol=1e-15)
    tangent = x-(k*x).sum(1, keepdims=True)*k
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    result = []
    axis = np.zeros_like(k)
    axis[:, 0] = 1.
    for j, rho in enumerate((1., 1.-1e-12, 1.-1e-6, .93, 1.)):
        first = axis if j == 4 else k
        # For the nonidentical keys, use the same last bits for the object under study.
        new = rho*first+np.sqrt((1-rho)*(1+rho))*basis
        np.testing.assert_allclose(new, rho*first+np.sqrt(1-rho**2)*tangent, atol=1e-13)
        state, _unused = step(np.zeros_like(noise[:, 0]), first, values[:, 0], first)
        tracker = SingleTrace(len(k), 16)
        tracker.push(first, alpha=.995, beta=1., corr=-.6, mark=True)
        q32 = first.astype('f')
        key32 = new.astype('f')
        p32 = np.float32(1)
        rows = []
        for n in range(1, 129):
            state, _unused = step(state, new, values[:, n], new, alpha=.995, beta=1.)
            tracker.push(new, alpha=.995, beta=1., corr=-.6)
            # Preserve the binary32 rounding order in the recurrence being tested.
            p32 *= np.float32(-.6)
            along = np.einsum('ij,ij->i', key32, q32)
            q32 = np.float32(.995)*(q32-key32*along[:, None])+key32*p32
            if n not in (1, 8, 32, 127, 128):
                continue
            y = state+.03*noise[:, len(rows)]
            def evaluate(q):
                return (q[:, None, :] @ y)[:, 0]
            def length(v):
                return np.sqrt((v*v).sum(-1))
            def normalized(q):
                v = evaluate(q)
                return v/length(v)[:, None]
            baseline = evaluate(first)
            magnitude = length(baseline)
            ref = normalized((.995**n)*(first-rho*new)+(-.6)**n*new)
            direct = baseline/magnitude[:, None]

            def loss(v):
                return ((v*magnitude[:, None]-values[:, 0])**2).sum(-1)

            both = []
            for q in (tracker.direction, q32):
                proposal = normalized(q.astype(float))
                norm = length(q.astype(float))
                tiny = norm <= 64*np.finfo(q.dtype).eps
                guard = np.where(tiny[:, None], direct, proposal)
                signed = direct*(-1.)**n if rho == 1 else proposal
                distance = length(proposal-ref)
                native = (q[:, None, :] @ y.astype(q.dtype))[:, 0]
                both.append(np.column_stack([distance, distance > .1, length(q) == 0, tiny,
                                             length(guard-ref), length(signed-ref), loss(proposal),
                                             loss(guard), loss(signed), loss(ref), norm,
                                             length(native) == 0, length(evaluate(q)) == 0]))
            rows.append(np.stack(both, 1))
        result.append(np.stack(rows, 2))
    return np.stack(result, 1)


def verify(folder=ROOT):
    seeds = range(686400, 690496)
    data = np.concatenate([trial(seeds[i:i+128]) for i in range(0, len(seeds), 128)])
    contrasts = []
    for i in range(2):
        last = data[:, :, i, 4, 0]
        contrasts.extend([last[:, 0]-last[:, 4], last[:, 0]-last[:, 3],
                          data[:, 0, i, 3, 4]-data[:, 0, i, 3, 5]])
    with (folder / 'overwrite_stability_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(row['seed']) for row in pairs], seeds)
    np.testing.assert_allclose(np.stack(contrasts, 1),
                               [[float(x) for x in list(r.values())[1:]] for r in pairs],
                               rtol=0., atol=1e-11)
    path = folder / 'overwrite_stability.csv'
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['scope'] != 'primary']
    panel = data.swapaxes(1, 2).reshape(len(seeds), -1)
    observed = np.array([[float(r[k]) for r in rows] for k in ('mean', 'se')])
    expected = np.array([panel.mean(0), panel.std(0, ddof=1)/np.sqrt(len(seeds))])
    # Avoid a relative check on the tiny residual of two nearly equal unit keys.
    np.testing.assert_allclose(observed, expected, atol=2e-9, rtol=0.)
    print(f'205 — {len(seeds)} seed contrasts and {len(rows)} descriptive rows, '
          f'maximum discrepancy {abs(observed-expected).max():.3g}.')
    intervals(path, 205)


if __name__ == '__main__':
    verify()
