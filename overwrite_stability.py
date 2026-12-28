"""Experiment 205. Test normalization of a vanishing cross moment under full overwrites."""
import sys

import numpy as np

from correlated_power import chain
from lab import unit
from seed_report import report
from trace_read import dot, propagate, read, reorient

TEST = range(686400, 690496)
CASES = (('same', 1.), ('near12', 1.-1e-12), ('near6', 1.-1e-6), ('typical', .93),
         ('axis', 1.))
TYPES = (np.float64, np.float32)
LAGS = (1, 8, 32, 127, 128)
ALPHA, R = .995, -.6
FIELDS = ('distance', 'above_point_one', 'native_zero_norm', 'tiny', 'guard_distance',
          'signed_distance', 'target_loss', 'guard_loss', 'signed_loss', 'analytic_loss',
          'trace_norm', 'native_zero_read', 'zero_read')


def inputs(seeds, dim=16):
    def normal(stream, shape):
        return np.stack([np.random.default_rng([s, 205, stream]).standard_normal(shape)
                         for s in seeds])

    first, other = normal(0, (2, dim)).transpose(1, 0, 2)
    k = unit(first)
    u = unit(other-k*dot(other, k)[:, None])
    values = chain(normal(1, (max(LAGS)+1, dim)), np.full((len(seeds), max(LAGS)), R))
    noise = normal(2, (len(LAGS), dim, dim))/np.sqrt(dim)
    return k, u, values, noise


def geometry(k, u, rho):
    """Return the overwrite key and the orthogonal residual without subtracting close keys."""
    if not -1 <= rho <= 1:
        raise ValueError('invalid key cosine')
    square = (1-rho)*(1+rho)
    sine = np.sqrt(square)
    return rho*k+sine*u, square*k-rho*sine*u


def traces(k, new, dtype):
    """h starts at k because the first write is marked. Cast every update to the selected type."""
    q, key = k.astype(dtype), new.astype(dtype)
    a, b, r = dtype(ALPHA), dtype(1.), dtype(R)
    product = dtype(1.)
    for lag in range(1, max(LAGS)+1):
        product *= r
        q = propagate(q, key, a, b)+product*key
        if lag in LAGS:
            yield q


def score(k, new, d, target, current, noise, lag, q):
    # Evaluate the main state and all reads in binary64, isolating the trace arithmetic.
    state = ALPHA**lag*d[..., None]*target[:, None, :]+new[..., None]*current[:, None, :]
    observed = state+.03*noise
    raw = read(observed, k)
    scale = np.linalg.norm(raw, axis=-1)
    if np.any(scale == 0):
        raise ArithmeticError('the relative error needs a nonzero reference length')
    exact = ALPHA**lag*d+R**lag*new
    reference, absent = reorient(observed, exact, raw)
    if absent.any():
        raise ArithmeticError('analytic read has no direction')
    estimate, missing = reorient(observed, q.astype(float), raw)
    norm = np.linalg.norm(q.astype(float), axis=1)
    tiny = norm <= 64*np.finfo(q.dtype).eps
    guard = np.where(tiny[:, None], raw, estimate)
    identical = (new == k).all(1)
    # For identical keys the exact norm-matched read is ±raw. Preserve exact ties.
    reference = np.where(identical[:, None], np.sign(R**lag)*raw, reference)
    signed = np.where(identical[:, None], (-1 if lag % 2 else 1)*raw, estimate)

    def distance(z):
        return np.linalg.norm(z-reference, axis=1)/scale

    def loss(z):
        return dot(z-target, z-target)

    err = distance(estimate)
    native_nul = np.linalg.norm(q, axis=1) == 0
    native_read = np.linalg.norm(read(observed.astype(q.dtype), q), axis=1) == 0
    return np.column_stack([err, err > .1, native_nul, tiny, distance(guard), distance(signed),
                            loss(estimate), loss(guard), loss(signed), loss(reference), norm,
                            native_read, missing])


def trial(seeds):
    k, u, v, noise = inputs(seeds)
    axis = np.zeros_like(k)
    axis[:, 0] = 1.
    cases = []
    for name, rho in CASES:
        first = axis if name == 'axis' else k
        new, d = geometry(first, u, rho)
        by_type = []
        for dtype in TYPES:
            by_lag = []
            for j, (lag, q) in enumerate(zip(LAGS, traces(first, new, dtype), strict=True)):
                by_lag.append(score(first, new, d, v[:, 0], v[:, lag], noise[:, j], lag, q))
            by_type.append(np.stack(by_lag, 1))
        cases.append(np.stack(by_type, 1))
    return np.stack(cases, 1)


def metrics(data):
    if data.shape[1:] != (len(CASES), len(TYPES), len(LAGS), len(FIELDS)):
        raise ValueError('expected a full overwrite panel')
    primary, descriptive = {}, {}
    for i, dtype in enumerate(TYPES):
        name = dtype.__name__
        last = data[:, :, i, -1, 0]
        primary[name+'_same_minus_axis'] = last[:, 0]-last[:, 4]
        primary[name+'_same_minus_typical'] = last[:, 0]-last[:, 3]
        primary[name+'_guard_minus_sign_127'] = data[:, 0, i, -2, 4]-data[:, 0, i, -2, 5]
        for j, (label, _) in enumerate(CASES):
            for t, lag in enumerate(LAGS):
                for f, column in zip(FIELDS, data[:, j, i, t].T, strict=True):
                    descriptive[f'{name} {label} lag={lag}', f] = column
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=205)
