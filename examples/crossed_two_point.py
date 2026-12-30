"""Exact sign reversal for two calibration values. See docs/two_point.md."""
from fractions import Fraction
from itertools import product
from math import isqrt, sqrt

import numpy as np

from gate_profile import Profile
from noise_location import Location
from query_moments import Archive, StateMoments

W, O = Fraction(9, 20), Fraction(11, 20)
RADII = {'F': Fraction(21, 1280), 'D': Fraction(27, 1280)}
OUTPUT = sum(RADII.values())


def support(layout, mode):
    """Equally likely assumed energies. X averages over the product of marginals."""
    if mode not in ('C', 'X', 'K') or layout not in RADII:
        raise ValueError('select layout F/D and mode C/X/K')
    signs = (-1, 1)
    pairs = product(signs, repeat=2) if mode == 'X' else (
        (i, -i if mode == 'C' else 0) for i in signs)
    return [(W+i*RADII[layout], O+j*OUTPUT) for i, j in pairs]


def local_threshold():
    """Weight at which the quadratic prediction changes sign."""
    mass = 1+W
    return 16*O/(mass*(3*O+2*mass)**2)


def _coefficients(write, output):
    """Exact intercept and rational bounds on the coefficient of sqrt(weight)."""
    mass = 1+write
    product = mass*output
    if not Fraction(1, 4) < product < 1:
        raise ValueError('interior gate not certified on the whole weight interval')
    constant = (1+W)/mass**2-2/mass
    factor = O/product-constant
    # Bound sqrt(product) from both sides, before taking any differences.
    unit = 10**24
    base = isqrt(product.numerator*unit**2//product.denominator)
    lower, upper = sorted((factor*base/unit, factor*(base+1)/unit))
    return constant, lower, upper


def bounds(mode):
    """For D minus F return A, B_low, B_high with loss gap A + B sqrt(weight)."""
    def average(layout):
        rows = [_coefficients(w, o) for w, o in support(layout, mode)]
        return [sum(column)/len(rows) for column in zip(*rows, strict=True)]
    f, lo_f, hi_f = average('F')
    d, lo_d, hi_d = average('D')
    return d-f, lo_d-hi_f, hi_d-lo_f


def root_bounds(mode):
    """Squared positive root. Values above one are outside the feasible range."""
    a, lo, hi = bounds(mode)
    if not (a > 0 and lo <= hi < 0):
        raise ArithmeticError('expected a positive intercept and negative slope')
    return (a/lo)**2, (a/hi)**2


def control(weight):
    """Two orthogonal old keys, zero state, last write along the first key."""
    if not 0. < weight < 1.:
        raise ValueError('old query weight must be in (0, 1)')
    key, anchor = np.eye(2)
    archive = Archive(np.diag([weight, 1.-weight]), np.zeros((2, 2)), np.zeros(2), 1)
    profile = Profile.create(StateMoments.empty(2), archive, key, anchor, alpha=1., corr=0.)
    return Location.create(profile)


def direct(weight, mode):
    """Solve the original joint optimization for every possible calibration."""
    model = control(weight)

    def losses(layout):
        values = []
        for w, o in support(layout, mode):
            choice = model.calibrated(float(w), float(o))
            values.append(model.value(choice, float(W)))
        return np.mean(values)

    return losses('D')-losses('F')


if __name__ == '__main__':
    print(f'Quadratic threshold {float(local_threshold()):.10f}')
    print('    intercept ×1e6    slope ×1e6      root')
    for mode in 'CXK':
        a, b, _ = bounds(mode)
        root, _ = root_bounds(mode)
        print(f'{mode} {float(a)*1.e6:16.6f} {float(b)*1.e6:13.6f} {float(root):14.10f}')
    print('weight      C ×1e6      X ×1e6      K ×1e6')
    for weight in (1./16., .25, .293, .50):
        values = []
        for mode in 'CXK':
            a, b, _ = bounds(mode)
            actual = direct(weight, mode)
            np.testing.assert_allclose(actual, float(a)+float(b)*sqrt(weight), atol=1.e-13, rtol=0.)
            values.append(actual*1.e6)
        print(f'{weight:6.4f}'+''.join(f'{v:+12.6f}' for v in values))
