"""Experiment 223. Nonuniform recovery of a cosine near orthogonality."""
import csv
import math
import sys

import numpy as np

from aligned_cosine import alignment, gain, projected_value
from empirical_read import from_system
from energy_read import compact_read
from lab import write_with_prediction
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_read import dot

TEST = range(1060800, 1068992)
WIDTHS = (4, 16, 64, 256, 1024, 4096)
PATHS = ('zero', 'one', 'three', 'slow', 'fixed')
R = .6
S = .8
FIELDS = ('M_R', 'M_K', 'raw_K', 'K_clipped', 'E_R', 'E_K', 'E_H', 'Z_R', 'Z_K', 'Z_H', 'C')


def key_cosine(path, n):
    """n is the dimension of the tangent space, not the full value width."""
    if path == 'fixed':
        return .75
    if path == 'slow':
        return 1./np.sqrt(1.+np.sqrt(n))
    scale = {'zero': 0., 'one': 1., 'three': 3.}[path]
    return scale/np.sqrt(n+scale**2)


def coordinate(seed, width):
    """Rotate the tangent draw into the three-dimensional span of all values."""
    rng = np.random.default_rng([seed, 223, width])
    x = rng.normal()
    return x/np.sqrt(x*x+rng.chisquare(width-2))


def raw_risk(a, n):
    scale2 = n*a*a/(1-a*a)
    return (4*R**2+scale2*S**2)/(scale2+2.)**2


def replay(a, z, width):
    """Operate on three coordinates. Use the original width in both corrections."""
    b = np.sqrt(1.-a*a)
    m = len(z)
    keys = (np.tile([1., 0.], (m, 1)), np.tile([0., 1.], (m, 1)), np.tile([b, a], (m, 1)))
    values = (np.tile([1., 0., 0.], (m, 1)), np.tile([0., 1., 0.], (m, 1)),
              np.column_stack([S*z, np.full(m, R), S*np.sqrt(1.-z*z)]))
    state = np.zeros((m, 2, 3))
    trace = SingleTrace(3*m, 2)
    for index, (key, value) in enumerate(zip(keys, values, strict=True)):
        state, prediction = write_with_prediction(state, key, value)
        w = prediction_cosine(value, prediction)
        if index < 2:
            projected = projected_value(state, value)
            cosines = np.tile(w, (3, 1))
        else:
            measured = alignment(key, prediction, projected, 1.)
            if not np.allclose(measured, a, rtol=0., atol=1e-14):
                raise ArithmeticError('incorrect alignment')
            raw = gain(measured, width)*w
            clipped = np.clip(raw, -1., 1.)
            cosines = np.stack([w, clipped, np.full(m, R)])
        trace.push(np.tile(key, (3, 1)), alpha=1., beta=1., corr=cosines.ravel(), mark=index == 1)
    queries = trace.direction.reshape(3, m, 2)
    gram = state @ state.swapaxes(-1, -2)
    eta = np.trace(gram, axis1=-2, axis2=-1)/width
    e = compact_read(state, queries).output
    z_read = from_system(state, gram, eta, queries).output
    # V^{-1}h in the rotated key basis [(-a,b),(b,a)].
    coeff = np.linalg.solve([[1., b*R], [b*R, 1.]], [b, R])
    linear = (coeff @ np.array([[-a, b], [b, a]])) @ state
    delta = np.concatenate([e, z_read, linear[None]])-values[1]
    return np.column_stack([(w-R)**2, (clipped-R)**2, (raw-R)**2, np.abs(raw) > 1.,
                            dot(delta, delta).T])


def trial(seeds):
    cells = {}
    for p in WIDTHS:
        z = np.array([coordinate(seed, p) for seed in seeds])
        for path in PATHS:
            a = key_cosine(path, p-1)
            cells[path, p] = replay(a, z, p)
    return cells


def metrics(cells):
    primary, descriptive = {}, {}
    for path in PATHS:
        for p in WIDTHS:
            label = f'{path} p={p}'
            y = dict(zip(FIELDS, cells[path, p].T, strict=True))
            for metric in 'MEZ':
                primary[f'{label} {metric}_R_minus_K'] = y[metric+'_R']-y[metric+'_K']
            if path != 'zero':
                primary[label+' Z_K_minus_H'] = y['Z_K']-y['Z_H']
                primary[label+' raw_K_minus_theory'] = y['raw_K']-raw_risk(key_cosine(path, p-1), p-1)
            for field, column in y.items():
                descriptive[label, field] = column
    return primary, descriptive


def limiting_loss(b, q):
    """Limiting Gram matrix in the rotated basis. q is a vector of last cosines."""
    target = np.array([b, R])
    gram = np.array([[1., b*R], [b*R, 1.]])
    query = np.stack([np.full_like(q, b), q], axis=-1)
    magnitude = dot(query @ gram, query)
    energy = query*(dot(query, query)/magnitude)[..., None]
    ridge = np.linalg.solve(gram, query[..., None])[..., 0]

    def loss(x):
        x = x/np.maximum(1., np.sqrt(dot(x @ gram, x)))[..., None]
        return 1.-2.*dot(x, target)+dot(x @ gram, x)

    return loss(energy), loss(ridge)


def limit(path):
    """Deterministic quadrature for the two paths with a nondegenerate limiting law."""
    a = .75 if path == 'fixed' else 0.
    b = math.sqrt(1.-a*a)
    scale = {'zero': 0., 'one': 1., 'three': 3.}.get(path)
    if scale is None:
        mu, std = R, 0.
    else:
        mu, std = R*scale**2/(scale**2+2.), S*scale/(scale**2+2.)
    raw = (mu-R)**2+std**2
    if std:
        # E hits the unit sphere at 0 and the positive root of x^3+x=2r.
        root = next(x.real for x in np.roots([1., 0., 1., -2.*R]) if x.imag == 0.)
        x, w = np.polynomial.legendre.leggauss(64)
        low = .5*math.erfc((1.+mu)/(math.sqrt(2.)*std))
        high = .5*math.erfc((1.-mu)/(math.sqrt(2.)*std))
        nodes, weights = [[-1., 1.]], [[low, high]]
        for left, right in ((-1., 0.), (0., root), (root, 1.)):
            q = left+(right-left)*.5*(x+1.)
            density = np.exp(-.5*((q-mu)/std)**2)/(math.sqrt(2.*math.pi)*std)
            nodes.append(q)
            weights.append(w*(right-left)*.5*density)
        clipped, mass = np.concatenate(nodes), np.concatenate(weights)
        clip_rate = low+high
    else:
        clipped, mass, clip_rate = np.array([mu]), np.ones(1), 0.
    if abs(mass.sum()-1.) > 1e-12:
        raise ArithmeticError('incorrect limiting probability mass')
    e, z = limiting_loss(b, np.r_[a*R, R, clipped])
    # Worst of the risks at +/-R, when the estimator only sees (w, a, p).
    lower = 0. if scale is None else R**2*math.erfc(scale*R/(S*math.sqrt(2.)))
    return [(a*R-R)**2, mass @ (clipped-R)**2, raw, clip_rate, e[0], e[2:] @ mass, e[1],
            z[0], z[2:] @ mass, z[1], a*a*S*S/(1.-(b*R)**2), lower]


if __name__ == '__main__':
    with open(sys.argv[2], 'w', newline='') as limits_out:
        writer = csv.writer(limits_out, lineterminator='\n')
        writer.writerow(['path', *FIELDS, 'two_sign_lower'])
        for path in PATHS:
            writer.writerow([path, *limit(path)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(trial(TEST)), rng_seed=223, count_repeats=True)
