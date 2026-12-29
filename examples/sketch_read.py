"""Run python -m examples.sketch_read for a small uncorrected rank reversal."""
import numpy as np

from conditional_sketch import MomentSketch


def run():
    # The first key reads the marked value exactly. Only the last two state
    # rows survive from the pre-mark state. No assumption on their prior law.
    s = np.array([[[1., 0., 0.], [3., np.sqrt(2.), 0.], [1., 0., 1.]]])
    v = np.array([[1., 0., 0.]])
    sigma = .03
    result = []
    for rank in range(3):
        sketch = MomentSketch.mark(s, v, rank)
        x = sketch.coefficient(sigma, load='none')
        signal = np.sum((s[0].T @ x[0]-v[0])**2)
        risk = signal+sigma**2*np.sum(x**2)
        result.append((rank, sketch.mass.item(), risk))
    return result


if __name__ == '__main__':
    for k, lost, error in run():
        print(f'残す列 {k}　捨てた固有値の和 {lost:.3f}　制限前の期待誤差 {error:.6f}')
