"""The best two switches can improve on a strict local minimum."""
import numpy as np

from half_query import prepare
from pair_search import Search
from row_code import decompose


def run():
    s = 1.e-4
    matrix = np.array([[.8, -.6*s], [.6, .8*s]])
    h = np.array([-.69, .2])
    sigma = .3
    factor = decompose(matrix)
    query = prepare(factor, h, sigma)
    search = Search.create(factor, query, sigma)
    candidates = search.near+search.step*np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    decoded = candidates @ matrix+sigma**2*np.linalg.solve(matrix, candidates.T).T
    distances = np.linalg.norm(decoded-h, axis=1)
    return search, distances


if __name__ == '__main__':
    state, errors = run()
    for label, error in zip(('none', 'first', 'second', 'both'), errors, strict=True):
        print(f'{label:6s} {error:.8f}')
    for mode, pick in [('greedy', state.greedy()), ('exhaustive', state.exhaustive())]:
        print(f'{mode:10s} {pick.saved.astype(float)}')
