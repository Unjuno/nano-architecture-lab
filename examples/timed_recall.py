"""Experiment 216. A known post-mark schedule, two observations of the same state."""
import numpy as np

from marked_gate import LAGS, MARK, sample, schedules
from projection_limit import SIGMAS
from timed_compare import TEST
from timed_memory import TimedMemory


def stream(inputs, retention, writing):
    keys, values, noise = inputs
    n, steps, d = keys.shape
    p = values.shape[-1]
    memory = TimedMemory(2*n, retention=retention, writing=writing)
    for t in range(steps):
        memory.write(np.tile(keys[:, t], (2, 1)), values[:, :, t].reshape(2*n, p))
        if memory.lag in LAGS:
            j = LAGS.index(memory.lag)
            for sigma in SIGMAS:
                perturbation = sigma*noise[:, :, j].reshape(2*n, d, p)
                q = memory.recall(sigma=sigma, noise=perturbation)
                yield memory, q, perturbation


def run(seeds, retention=.995, writing=.5):
    key_rates, value_rates, _, _ = schedules()
    inputs = sample(seeds, key_rates, value_rates)
    target = inputs[1][:, :, MARK]
    losses = []
    for _, result, _ in stream(inputs, retention, writing):
        output = result.output.reshape(target.shape)
        losses.append(np.sum((output-target)**2, axis=-1).mean(0))
    return np.stack(losses, 1).reshape(len(seeds), len(LAGS), len(SIGMAS))


if __name__ == '__main__':
    scores = run(TEST[:128])
    print('実験216の先頭128シード　指定後の保持率0.995、書き込み率0.5')
    print('追加件数   Q の平均二乗誤差')
    print('            雑音0.03    雑音0.30')
    for lag, row in zip(LAGS, scores.mean(0), strict=True):
        print(f'{lag:8d}  {row[0]:11.5f} {row[1]:11.5f}')
