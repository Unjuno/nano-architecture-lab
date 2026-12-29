"""Compare experiment 224 and 226 memories side by side on variable-rate writes."""
import numpy as np

from marked_gate import MARK
from projected_energy import ProjectedEnergyMemory
from projection_energy import SIGMAS, TEST
from routed_memory import ProjectedMemory
from term_retention import inputs, LAGS
from variable_write import schedule


def run(seeds, regime='five'):
    """Return squared errors for both methods, paired over identical keys, values and noise."""
    keys, values, noise = inputs(seeds)
    rates = schedule(seeds, regime)
    n, steps, d = keys.shape
    p = values.shape[-1]
    methods = (ProjectedMemory(4*n, d, p), ProjectedEnergyMemory(4*n, d, p))
    target = values[:, :, MARK]
    readings = []
    for t in range(steps):
        lag = t-MARK
        beta = np.tile(rates[:, lag-1], 4) if lag > 0 else (1. if lag == 0 else .5)
        key = np.tile(keys[:, t], (4, 1))
        value = np.tile(values[:, :, t].reshape(2*n, p), (2, 1))
        perturb = None
        if lag in LAGS:
            raw = noise[:, :, LAGS.index(lag)].reshape(2*n, d, p)
            perturb = np.concatenate([s*raw for s in SIGMAS])
        conventional, compact = [
            m.step(key, value, alpha=.995, beta=beta, mark=lag == 0, query=lag in LAGS,
                   noise=perturb) for m in methods]
        np.testing.assert_array_equal(methods[0].state, methods[1].state)
        if perturb is None:
            continue
        if conventional.fallback.any() or compact.absent.any():
            raise ArithmeticError('no common direction')
        c, b = conventional.output, compact.output
        length = np.linalg.norm(c, axis=-1)
        if not (length > 0.).all():
            raise ArithmeticError('zero conventional read')
        np.testing.assert_allclose(c/length[:, None], b/compact.length[:, None],
                                   atol=1.e-12, rtol=0.)
        errors = [np.sum((v.reshape(2, 2, n, p)-target)**2, axis=-1).mean(1) for v in (c, b)]
        readings.append(np.stack(errors, -1))
    return np.stack(readings, 2).swapaxes(0, 1)


if __name__ == '__main__':
    scores = run(TEST[:128]).mean(0)
    print('実験226の先頭128シード　書き込み率5段階　平均二乗誤差')
    print('C は通常の長さ、B は選んだ方向から求めた長さ。主状態と出力の向きを照合済み。')
    for sigma, panel in zip(SIGMAS, scores, strict=True):
        print(f'雑音の尺度 {sigma:.2f}')
        print('追加件数        C          B        C − B')
        for lag, (c, b) in zip(LAGS, panel, strict=True):
            print(f'{lag:6d}    {c:.6f}   {b:.6f}   {c-b:+.6f}')
        c, b = panel[:8].mean(0)
        print(f'1〜8平均   {c:.6f}   {b:.6f}   {c-b:+.6f}')
