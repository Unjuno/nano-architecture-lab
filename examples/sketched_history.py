"""Run python -m examples.sketched_history. Keep two columns for a six-dimensional key."""
import numpy as np

from key_sketch import KeySketch
from lab import unit, write_with_prediction


def run():
    rng = np.random.default_rng(123)
    keys = unit(rng.normal(size=(18, 6)))[:, None]
    values = unit(rng.normal(size=(18, 12)))[:, None]
    sketch = KeySketch.empty(1, 6, 2)
    state = np.zeros((1, 6, 12))
    for t in range(10):
        state, _ = write_with_prediction(state, keys[t], values[t], alpha=.995, beta=.5)
        sketch = sketch.append(keys[t])
    anchor = keys[10]
    state, _ = write_with_prediction(state, anchor, values[10], alpha=.995)
    for t in range(11, 18):
        z = sketch.direction(keys[t], anchor)
        state *= .995
        delta = values[t]-(keys[t][:, None] @ state)[:, 0]
        state += z[..., None]*delta[:, None]
        sketch = sketch.append(keys[t])
    restored = (anchor[:, None] @ state)[:, 0]/.995**7
    return sketch, np.linalg.norm(restored-values[10])


if __name__ == '__main__':
    record, difference = run()
    print(f'キー {record.count}件　係数 {record.factor.size}個　残した二乗和の割合 {record.fraction()[0]:.4f}')
    print(f'指定値との距離 {difference:.3g}')
