"""A hidden value-cosine sign and the sign of its residual are different decisions."""
import numpy as np

from cosine_level import infer


def examples():
    return [infer(.10, .40, .15, 5, 0.), infer(.05, .20, .15, 1, 0.), infer(.10, .20, .60, 5, -.25)]


def conditional_risk(estimate):
    prob = 21./34.
    return prob*(estimate-.125)**2+(1.-prob)*(estimate+.625)**2


if __name__ == '__main__':
    a, line, shift = examples()
    for item in (a, line, shift):
        print(f'{item.feasible} signs   H={item.hard:.6f}   M={item.mode:.6f}   B={item.mean:.6f}')
    print(f'P(+ | observation)={a.positive:.6f}')
    for x in (a.mode, a.mean):
        print(f'MSE({float(x):.6f})={conditional_risk(x):.6f}')
    np.testing.assert_allclose(conditional_risk(a.mode)-conditional_risk(a.mean), (a.mean-a.mode)**2)
