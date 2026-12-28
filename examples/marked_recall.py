"""Small vector-only replay of the first 128 seeds in experiment 201.

Run from the repository root with python -m examples.marked_recall.
"""
import numpy as np

from lab import step
from marked_gate import LAGS, MARK, SIGMA, sample, schedules
from trace_read import CorrelatedDirection, WriteDirection, read, reorient


def run(seeds):
    key_corr, corr, alpha, beta = schedules()
    keys, draws, noises = sample(seeds, key_corr, corr)
    result = []
    for values, noise in zip(draws, noises, strict=True):
        state = np.zeros((len(keys), keys.shape[-1], values.shape[-1]))
        write = WriteDirection()
        correlated = CorrelatedDirection(len(keys), keys.shape[-1])
        rows = []
        for t in range(keys.shape[1]):
            k = keys[:, t]
            state, _ = step(state, k, values[:, t], k, alpha=alpha[t], beta=beta[t])
            # Both trackers see keys and gates. Only H needs the adjacent cosine.
            write.push(k, alpha=alpha[t], beta=beta[t], mark=t == MARK)
            correlated.push(k, corr=corr[t], alpha=alpha[t], beta=beta[t], mark=t == MARK)
            if t == MARK:
                marked_key = k.copy()
            if t-MARK in LAGS:
                observed = state+SIGMA*noise[:, LAGS.index(t-MARK)]
                raw = read(observed, marked_key)
                f, _ = reorient(observed, write.direction, raw)
                h, _ = reorient(observed, correlated.direction, raw)
                # Only the evaluation uses the original target.
                errors = [np.sum((y-values[:, MARK])**2, axis=1) for y in (raw, f, h)]
                rows.append(np.column_stack(errors))
        result.append(np.stack(rows, axis=1))
    return np.mean(result, axis=0)


if __name__ == '__main__':
    trial = run(range(644600, 644728))
    print('実験201の先頭128シード　平均二乗誤差')
    print('追加件数  通常のキー    係数 F    相関込み H')
    for lag, row in zip(LAGS, trial.mean(0), strict=True):
        print(f'{lag:7d}  {row[0]:10.5f}  {row[1]:9.5f}  {row[2]:11.5f}')
