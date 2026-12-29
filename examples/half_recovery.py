"""Run python -m examples.half_recovery. A small decoded error can hide a large inverse."""
import numpy as np

from half_query import prepare, restore, store
from row_code import decompose


def run():
    rows = []
    for smallest in [1.e-2, 1.e-4, 1.e-6, 1.e-8]:
        left = np.array([[.8, -.6], [.6, .8]])
        state = left @ np.diag([1., smallest])
        target = np.array([.8, .6])
        sigma = .30
        factor = decompose(state)
        query = prepare(factor, target, sigma)
        half = store(query, True).astype(float)
        plain = restore(factor, half, sigma)
        safe = restore(factor, half, sigma, limit=True)
        biased = restore(factor, query, sigma, limit=True)
        rows.append([smallest, np.linalg.norm(half-query), np.linalg.norm(plain-target),
                     np.linalg.norm(safe-target), np.linalg.norm(biased-target)])
    return np.array(rows)


if __name__ == '__main__':
    print('最小特異値　丸め幅　復元誤差　制限後の誤差　制限だけの誤差')
    for row in run():
        print(*(f'{x:.7g}' for x in row))
