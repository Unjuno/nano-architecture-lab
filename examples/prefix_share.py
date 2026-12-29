"""Run python -m examples.prefix_share. Two paths with the same final writing direction."""
import numpy as np

from key_history import KeyHistory
from lab import unit, write_with_prediction
from prefix_history import FixedShare, repeated


def run():
    rng = np.random.default_rng(712)
    keys = unit(rng.normal(size=(8, 4)))
    values = unit(rng.normal(size=(8, 6)))
    state = np.zeros((1, 4, 6))
    for t in range(3):
        state, _ = write_with_prediction(state, keys[t:t+1], values[t:t+1], alpha=.995,
                                        beta=.5 if t < 2 else 1.)
    first = second = state
    prefix = KeyHistory.collect(keys[None, :2])
    weighted = repeated(prefix, 3)
    fixed = FixedShare.start(prefix, 6/10)
    records = []
    for t in range(3, 8):
        k, v, m = keys[t:t+1], values[t:t+1], keys[2:3]
        step1, weighted = weighted.write(first, k, v, m, alpha=.995)
        step2, fixed = fixed.write(second, k, v, m, alpha=.995)
        first, second = step1.state, step2.state
        records.append((t-2, np.linalg.norm(step1.direction-step2.direction),
                        np.linalg.norm(first-second),
                        np.linalg.norm((m @ (first-second)[0])/.995**(t-2))))
    return np.array(records)


if __name__ == '__main__':
    print('追加件数　方向の差　状態の差　指定した値の読み出しの差')
    for lag, *row in run():
        print(int(lag), *(f'{x:.7f}' for x in row))
