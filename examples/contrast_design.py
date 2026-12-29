"""Two calibration worlds indistinguishable with alternating signs."""
import numpy as np

from examples.noise_budget import example
from four_probes import covariance
from noise_location import Location


def worlds():
    return (.1, .1, 0., .8), (.45, .1, .35, .1)


def attainable():
    """Compare knowing which world was drawn, and choosing once at the midpoint."""
    problem = Location.create(example())
    left, right = (x[0] for x in worlds())
    middle = .5*(left+right)
    fixed = problem.optima(middle)
    rows = []
    for write in (left, right):
        best = problem.optima(write)
        extra = problem.value(fixed, write)-problem.value(best, write)
        rows.append([write, best.gate, best.response, fixed.gate, fixed.response, extra])
    return np.array(rows)


if __name__ == '__main__':
    for method in 'BU':
        for label, mix in zip('LH', worlds(), strict=True):
            print(method, label, 'contrast covariance')
            print(covariance(method, *mix).round(6))
    print('write     gate      response  fixed gate  fixed t   excess')
    table = attainable()
    for row in table:
        print('  '.join(f'{x:.6f}' for x in row))
    print('lowest possible mean excess based on alternating-sign contrasts', table[:, -1].mean())
