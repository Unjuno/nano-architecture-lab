"""Check 223 directly in a two-row Gram basis and integrate over the sphere."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import betaln, ndtr

if __package__:
    from .verify_panels import verify
else:
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1060800, 1068992)
WIDTHS = (4, 16, 64, 256, 1024, 4096)
PATHS = ('zero', 'one', 'three', 'slow', 'fixed')
FIELDS = 'M_R M_K raw_K K_clipped E_R E_K E_H Z_R Z_K Z_H C'.split()


def distribution(path, p):
    """Express the measurement as an affine function of sqrt(n) z."""
    n = p-1
    if not np.isfinite(n):
        a = .75 if path == 'fixed' else 0.
        return a, {'zero': 0., 'one': 1., 'three': 3.}.get(path, np.inf)
    lam = {'zero': 0., 'one': 1., 'three': 3., 'slow': n**.25, 'fixed': 3.*np.sqrt(n/7.)}[path]
    return lam/np.hypot(lam, np.sqrt(n)), lam


def losses(path, p, t):
    """The rows of S in the new basis are -a*v1+b*v2 and v3."""
    a, lam = distribution(path, p)
    b = np.sqrt(1.-a*a)
    noise = .8*t/np.sqrt(p-1)
    w = .6*a+b*noise
    raw = .6+0.*t if not np.isfinite(lam) else lam*(.6*lam+.8*t)/(2.+lam*lam)
    k = np.clip(raw, -1., 1.)
    cross = b*.6-a*noise
    h = .6+0.*t

    def energy(x, y):
        return x*x+2.*cross*x*y+y*y

    def error(x, y, factor):
        return 1.-2.*factor*(b*x+.6*y)+factor**2*energy(x, y)

    def e(g):
        power = energy(b, g)
        factor = np.minimum((b*b+g*g)/power, 1./np.sqrt(power))
        return error(b, g, factor)

    def z(g):
        d = 1.+2./p
        x = d*b-cross*g
        y = d*g-cross*b
        return error(x, y, 1./np.maximum(d*d-cross*cross, np.sqrt(energy(x, y))))

    c = error(.64*b, .6*a*a, 1./(1.-.36*b*b))
    return np.stack([(w-.6)**2, (k-.6)**2, (raw-.6)**2, np.abs(raw) > 1.,
                     e(w), e(k), e(h), z(w), z(k), z(h), c], -1)


def coordinate(s, p):
    rng = np.random.default_rng((s, 223, p))
    x = rng.standard_normal()
    return x*np.sqrt((p-1)/(x*x+rng.chisquare(p-2)))


def summaries(seeds):
    primary, descriptive = {}, {}
    draws = {p: np.array([coordinate(s, p) for s in seeds]) for p in WIDTHS}
    for path in PATHS:
        for p, t in draws.items():
            label = f'{path} p={p}'
            x = losses(path, p, t).T
            for name, i in [('M_R_minus_K', 0), ('E_R_minus_K', 4), ('Z_R_minus_K', 7)]:
                primary[label+' '+name] = x[i]-x[i+1]
            if path != 'zero':
                a, _ = distribution(path, p)
                f = a*(p-1)/(2.+(p-3)*a*a)
                risk = (f*a-1)**2*.36+f*f*(1.-a*a)*.64/(p-1)
                primary[label+' Z_K_minus_H'] = x[8]-x[9]
                primary[label+' raw_K_minus_theory'] = x[2]-risk
            for name, column in zip(FIELDS, x, strict=True):
                descriptive[label, name] = column
    return primary, descriptive


def integrate(path, p):
    """Integrate against the scaled spherical density (normal in the limit)."""
    n = p-1
    a, lam = distribution(path, p)
    if np.isfinite(n):
        log_scale = -.5*np.log(n)-betaln(.5, .5*(n-1))

        def density(t):
            return np.exp(log_scale+.5*(n-3)*np.log1p(-t*t/n))
    else:
        def density(t):
            return np.exp(-.5*t*t)/np.sqrt(2.*np.pi)
    # The omitted tails beyond 14 are negligible even for the quadratic raw loss.
    limit = min(14., np.sqrt(n))
    points = [0.]
    if 0 < lam < np.inf:
        points.extend((s*(2.+lam*lam)/lam-.6*lam)/.8 for s in (-1., 1.))
    integrated, err = quad_vec(lambda t: losses(path, p, t)*density(t), -limit, limit,
                               points=points, epsabs=2e-11, epsrel=2e-11)
    if err > 1e-10:
        raise ArithmeticError('integration failed')
    theoretical = .64*a*a/(.64+.36*a*a)
    if abs(integrated[-1]-theoretical) > 1e-10:
        raise ArithmeticError('linear risk mismatch')
    return integrated


def verify_law(directory):
    with (directory/'weak_alignment_limits.csv').open() as handle:
        table = csv.reader(handle)
        if next(table) != ['path', *FIELDS, 'two_sign_lower']:
            raise ValueError('wrong limiting law fields')
        rows = list(table)
    if [r[0] for r in rows] != list(PATHS):
        raise ValueError('wrong limiting laws')
    expected = {}
    for path, *values in rows:
        x = integrate(path, np.inf)
        _, lam = distribution(path, np.inf)
        lower = .72*ndtr(-.75*lam)
        np.testing.assert_allclose(np.array(values, float), np.r_[x, lower], atol=1e-10, rtol=0.)
        if lower-x[1] > 1e-10:
            raise ArithmeticError('sign bound violated')
        for p in WIDTHS:
            f = integrate(path, p)
            label = f'{path} p={p}'
            for symbol, i in [('M', 0), ('E', 4), ('Z', 7)]:
                expected[f'{label} {symbol}_R_minus_K'] = f[i]-f[i+1]
            if path != 'zero':
                expected[label+' Z_K_minus_H'] = f[8]-f[9]
                expected[label+' raw_K_minus_theory'] = 0.
    with (directory/'weak_alignment.csv').open() as handle:
        primary = [r for r in csv.DictReader(handle) if r['scope'] == 'primary']
    if [r['metric'] for r in primary] != list(expected):
        raise ValueError('wrong integration labels')
    outside = []
    for row in primary:
        target = expected[row['metric']]
        if not float(row['joint_lower']) <= target <= float(row['joint_upper']):
            outside.append((row['metric'], target))
    print(f'223 — checked all 5 limits and 30 finite laws. Population contrasts outside '
          f'the joint intervals: {len(outside)}/{len(expected)}. {outside}', flush=True)


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    verify_law(directory)
    verify(directory/'weak_alignment.csv', 223, SEEDS, *summaries(SEEDS))
