"""Replay R without supplying the adjacent cosines to the memory."""
import numpy as np

from marked_gate import LAGS, MARK, SIGMA, sample, schedules
from predicted_memory import PredictedMemory


def run(seeds):
    key_schedule, corr, alpha, beta = schedules()
    keys, draws, noise = sample(seeds, key_schedule, corr)
    result = []
    for values, jitter in zip(draws, noise, strict=True):
        memory = PredictedMemory(len(keys), keys.shape[-1], values.shape[-1])
        panel = []
        for t in range(keys.shape[1]):
            memory.write(keys[:, t], values[:, t], alpha=alpha[t], beta=beta[t], mark=t == MARK)
            if t-MARK in LAGS:
                out = memory.recall(noise=SIGMA*jitter[:, LAGS.index(t-MARK)])
                # Evaluation only. The memory never receives a copy of the target for recall.
                panel.append(np.column_stack([np.sum((x-values[:, MARK])**2, axis=1)
                                              for x in (out.ordinary, out.output)]))
        result.append(np.stack(panel, 1))
    return np.mean(result, 0)


if __name__ == '__main__':
    losses = run(range(678000, 678128))
    print('実験204の先頭128シード　平均二乗誤差')
    print('追加件数  通常のキー  予測からの代用値')
    for lag, row in zip(LAGS, losses.mean(0), strict=True):
        print(f'{lag:7d}  {row[0]:10.5f}  {row[1]:16.5f}')
