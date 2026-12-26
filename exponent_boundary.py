"""Exact block sums for piecewise constant key correlations at dimension ten."""
import csv
import sys

import numpy as np

from duration_boundary import SIZE
from gate_rank import profile
from route_exponent import KEEP, LENGTH, MID, RHOS, RULES
from route_window import PREFIX


def segment(power, count, rho, exponent):
    """Append count identical transitions to a sum of squared classification gates."""
    u = 1-rho**2
    decay2 = (1-u/9)**2
    factor = decay2**count
    return factor*power + u**(2*exponent)*(1-factor)/(1-decay2)


def ratios(before, after, exponent, age, duration):
    """Keep only the 336 transitions in the window, ordered oldest to newest."""
    start = np.clip(SIZE+KEEP-age, 0, SIZE)
    stop = np.clip(SIZE+KEEP-age+duration, 0, SIZE)
    def accumulate(power, left, right, inject):
        lo = np.clip(start, left, right)
        hi = np.clip(stop, left, right)
        for count, rho in ((lo-left, before), (hi-lo, after), (right-hi, before)):
            if inject:
                power = segment(power, count, rho, exponent)
            else:
                power = power*(1-(1-rho**2)/9)**(2*count)
        return power
    half = SIZE//2
    old = accumulate(0., 0, half, True)
    old = accumulate(old, half, SIZE, False)
    recent = accumulate(0., half, SIZE, True)
    return old/(old+recent)


def report(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'exponent', 'duration', 'opposite_count',
                     'first_age', 'last_age', 'min_share', 'max_share'])
    ref = profile(MID)[-14:]**2
    threshold = ref[:7].sum()/ref.sum()
    for before, after in (RHOS, RHOS[::-1]):
        for width, exponent in RULES:
            if width != 14:
                continue
            for duration in range(1, 121):
                ages = np.arange(duration, LENGTH-PREFIX+1)
                share = ratios(before, after, exponent, ages, duration)
                hits = ages[(share > threshold) == (after > MID)]
                writer.writerow([before, after, exponent, duration, len(hits),
                                 hits[0] if len(hits) else '', hits[-1] if len(hits) else '',
                                 f'{share.min():.12g}', f'{share.max():.12g}'])


if __name__ == '__main__':
    report(sys.stdout)
