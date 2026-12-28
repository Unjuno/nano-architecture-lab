"""Run experiment 213's J without access to other values or future gates."""
import numpy as np

from marked_gate import LAGS, MARK, SIGMA
from route_timing import CELLS, TEST
from route_trace import sample
from routed_memory import RoutedMemory


def stream(keys, values, noise, first, later):
    n, steps, dim = keys.shape
    width = values.shape[-1]
    memory = RoutedMemory(2*n, dim, width)
    for t in range(steps):
        lag = t-MARK
        beta = .5 if lag < 0 else 1. if lag == 0 else first if lag == 1 else later
        jitter = None
        if lag in LAGS:
            jitter = SIGMA*noise[:, :, LAGS.index(lag)].reshape(2*n, dim, width)
        result = memory.step(np.tile(keys[:, t], (2, 1)), values[:, :, t].reshape(2*n, width),
                             alpha=.995, beta=beta, mark=lag == 0, query=lag in LAGS, noise=jitter)
        if result is not None:
            yield result.output.reshape(2, n, width)


def run(seeds):
    keys, values, noise = sample(seeds)
    scores = []
    for b, c in CELLS:
        losses = [np.sum((output-values[:, :, MARK])**2, axis=2).mean(0)
                  for output in stream(keys, values, noise, b, c)]
        scores.append(np.stack(losses, 1))
    return np.stack(scores, 1)


if __name__ == '__main__':
    data = run(TEST[:128])
    print('実験213の先頭128シード　指定後の読み分け J の平均二乗誤差')
    print('直後　その後  ' + '  '.join(f'{lag:5d}件後' for lag in LAGS) + '      平均')
    for (first, later), row in zip(CELLS, data.mean(0), strict=True):
        print(f'{first:4.1f}  {later:6.1f}  ' + '  '.join(f'{x:8.5f}' for x in [*row, row.mean()]))
