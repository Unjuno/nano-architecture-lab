"""Population differences in estimator variance before truncation, for four reads."""
import numpy as np

from probe_design import GROUPS
from probe_layouts import estimator_covariance


def difference(energies, sign, samples):
    """3+1 minus 2+2. Coordinates are estimates of write, read and total."""
    if sign not in (-1, 1) or not isinstance(samples, int) or samples <= 0:
        raise ValueError('need the last sign and the number of independent coordinates')
    w, c, h, r = energies
    return (r/(16.*samples))*np.array([
        4.*(3.*w+(1.-sign)*c+h+3.*r),
        r-8.*(c+h),
        12.*w+4.*(1.+sign)*c+4.*h+5.*r,
    ])


def variances(mode, energies, rows=8, dimension=16):
    cov = estimator_covariance(mode, energies, rows, dimension)
    return np.array([cov[0, 0], cov[1, 1], cov.sum()])


if __name__ == '__main__':
    print('Extra variance relative to the 2+2 layout, in millionths')
    print('group   3+1       write           read         total')
    for group, energies in GROUPS.items():
        for mode, s in (('F', 1), ('D', -1)):
            delta = variances(mode, energies)-variances('U', energies)
            np.testing.assert_allclose(delta, difference(energies, s, 128), atol=1.e-15)
            delta[abs(delta) < 1.e-15] = 0.
            print(f'{group:>3}      {mode}   '+''.join(f'{x:+14.6f}' for x in delta*1.e6))
