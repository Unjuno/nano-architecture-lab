"""Replay E_R without keeping the marked key or requiring the true correlations."""
import numpy as np

from marked_gate import LAGS, MARK, SIGMA, sample, schedules
from predicted_memory import CompactMemory
from trace_gates import gate_schedule


def stream(keys, values, noise, alpha, beta):
    """Yield reads in chronological order. Only the external scorer needs the target."""
    batch, steps, dim = keys.shape
    memory = CompactMemory(batch, dim, values.shape[-1])
    for t in range(steps):
        memory.write(keys[:, t], values[:, t], alpha=alpha[t], beta=beta[t], mark=t == MARK)
        if t-MARK in LAGS:
            jitter = SIGMA*noise[:, LAGS.index(t-MARK)]
            yield memory.recall(noise=jitter)


def run(seeds, retention=.995, writing=.5):
    key_schedule, corr, _, _ = schedules()
    alpha, beta = gate_schedule(retention, writing)
    keys, draws, noise = sample(seeds, key_schedule, corr)
    result = []
    for values, jitter in zip(draws, noise, strict=True):
        panel = []
        for recalled in stream(keys, values, jitter, alpha, beta):
            loss = np.sum((recalled.output-values[:, MARK])**2, axis=1)
            panel.append(np.column_stack([loss, recalled.length, recalled.unit_limit]))
        result.append(np.stack(panel, 1))
    return np.mean(result, 0)


if __name__ == '__main__':
    data = run(range(707300, 707428))
    print('実験207の先頭128シード　指定後の保持率0.995、書き込み率0.5')
    print('追加件数  平均二乗誤差  平均の長さ  単位長で制限した割合')
    for lag, row in zip(LAGS, data.mean(0), strict=True):
        print(f'{lag:7d}  {row[0]:12.5f}  {row[1]:10.5f}  {row[2]:19.1%}')
