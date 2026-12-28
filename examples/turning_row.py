"""A partial write that removes more of the marked target than a full write."""
import numpy as np

from lab import write_with_prediction
from moving_row import peak_rate, rotation


def example():
    alpha = .995
    state = np.eye(2, 3)[None]
    key = np.array([[1., 0.]])
    target = state[:, 0]
    value = np.array([[-.6, 0., .8]])
    turning = rotation(state, key)
    for beta in (.5, peak_rate(1., -.6, alpha=alpha), 1.):
        updated, _ = write_with_prediction(state, key, value, alpha=alpha, beta=beta)
        actual = updated[0].T @ np.linalg.lstsq(updated[0].T, target[0], rcond=None)[0]
        minimum = np.sum((actual-target[0])**2)
        predicted = turning.loss(target, value, alpha=alpha, beta=beta)[0]
        np.testing.assert_allclose(minimum, predicted, atol=1.e-13, rtol=0.)
        yield beta, alpha*(1.-beta), minimum


if __name__ == '__main__':
    print('書き込み率   指定値の係数   行空間での最小二乗誤差')
    for item in example():
        print('   '.join(f'{x:10.6f}' for x in item))
