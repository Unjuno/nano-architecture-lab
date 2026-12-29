"""Run with python -m examples.guarded_history from the repository root."""
import numpy as np

from key_history import KeyHistory
from lab import write_with_prediction


def run():
    k1, k2, m = np.eye(3)
    history = KeyHistory.collect(np.array([[k1, k2]]))
    state = np.zeros((1, 3, 2))
    values = np.array([[1., 0.], [0., 1.], [.6, .8]])
    for k, v in zip((k1, k2, m), values, strict=True):
        state, _ = write_with_prediction(state, k[None], v[None])
    # The marked key is not counted among probes. Only its decayed read is protected.
    rows = []
    for t, key in enumerate([m, .8*m+.6*k1, k2, .8*m+.6*k1], 1):
        value = -values[2:3]
        step, history = history.write(state, key[None], value, m[None], alpha=.995)
        state = step.state
        restored = m @ state[0]/.995**t
        new_loss = np.sum((key @ state[0]-value[0])**2)
        rows.append((t, history.count, restored, new_loss))
    return rows


if __name__ == '__main__':
    for lag, count, estimate, loss in run():
        print(f'{lag}件後　集計したキー{count}件　指定値 {estimate.round(6)}　新しい値の誤差 {loss:.6f}')
