"""Minimax regret when the read noise scale lies in an interval."""
import numpy as np

from gate_profile import Profile
from noise_choice import best, robust
from query_moments import Archive, StateMoments


def example():
    key, marked = np.eye(2)
    archive = Archive(np.diag([1., 15.]), np.zeros((2, 2)), key, 16)
    return Profile.create(StateMoments.empty(2), archive, key, marked, alpha=1., corr=0.)


def compare(left=.3, right=1.):
    """Use the closed-form interior solution from the example in experiment 250."""
    if not 4./17. <= left < right <= 4.:
        raise ValueError('choose scales 4/17 <= left < right <= 4')
    model = example()
    variance = np.square([left, right])
    scales = np.sqrt(variance)
    midpoint = variance.mean()
    gates = np.array([best(model, variance[0]), best(model, midpoint),
                      robust(model, *variance), best(model, variance[1])])
    cost = model.value(gates[:, None], scales)
    regret = cost-(scales/2.-variance/16.)
    return np.column_stack([gates, model.direction(gates)[:, 0], regret, regret.max(1)])


if __name__ == '__main__':
    print('mode  gate      response  low       high      worst')
    for mode, row in zip('VMEU', compare(), strict=True):
        print(mode, '   ', '  '.join(f'{x:.6f}' for x in row))
