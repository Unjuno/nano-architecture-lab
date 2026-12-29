"""Run python -m examples.previous_key. Each estimator retains just two numbers."""
import numpy as np

from lab import write_with_prediction
from previous_probe import estimate, probes


def encode_pair(beta):
    # State and a single chosen code would suffice in a stream.
    state = np.zeros((1, 2, 4))
    k = np.array([[1., 0.]])
    v = np.array([[1., 0., 0., 0.]])
    state, _ = write_with_prediction(state, k, v)
    k = np.array([[.8, .6]])
    v = np.array([[.6, .8, 0., 0.]])
    state, _ = write_with_prediction(state, k, v, alpha=.995, beta=beta)
    first, refined = probes(state, k, v)
    return state, first.code, refined.code


def read_pair(beta):
    state, first, refined = encode_pair(beta)
    # The incoming value has cosine 0.6 with the preceding one.
    incoming = np.array([[.36, .48, .8, 0.]])
    return [float(estimate(state, c, incoming)[0]) for c in (first, refined)]


if __name__ == '__main__':
    for rate in (.5, 1.):
        left, right = read_pair(rate)
        print(f'書き込み率 {rate}　L {left:.6f}　G {right:.6f}　真の内積 0.600000')
