"""Run python -m examples.support_jump for the two limiting readouts at zero."""
from itertools import product

import numpy as np

from empirical_read import bound
from write_support import jump, restricted, span


def run(beta, *, right=False):
    """Average every sign pattern of centered noise with identical variances."""
    mark = np.diag([1., 0.])
    key = np.array([[0., 1.]])
    even = span(mark, key[:0])
    all_keys = span(mark, key)
    state = np.diag([1., beta])
    moment = state @ state.T
    sigma = .1
    u = np.array([1., 1.-beta])
    q = all_keys if right or beta else even
    x = restricted(moment, u, q, sigma)
    noise = np.array(list(product((-1., 1.), repeat=4))).reshape(-1, 2, 2)*sigma/np.sqrt(2.)
    results = (state+noise).transpose(0, 2, 1) @ x
    target = np.array([1., 0.])

    def loss(y):
        return np.sum((y-target)**2, -1).mean()

    return loss(results), loss(bound(results).output), jump(even, all_keys, np.ones(2), 1., sigma)


if __name__ == '__main__':
    for rate, right in [(0., False), (0., True), (.00001, False), (.01, False)]:
        before, after, _ = run(rate, right=right)
        name = '右極限' if right else f'{rate:.5f}'
        print(f'{name}　制限前 {before:.8f}　制限後 {after:.8f}')
