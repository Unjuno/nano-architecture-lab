"""Run python -m examples.amplifying_keys. The four paths receive the same keys."""
import numpy as np

from bounded_write import step as limited
from guarded_write import metric, step
from key_history import KeyHistory
from lab import write_with_prediction

ALPHA = .995
MIN_GAIN = ALPHA*np.sqrt(1075.)/29.


def run(count=128):
    m, old = np.eye(3)[:2, None, :]
    one = np.ones((1, 1))
    state = np.zeros((1, 3, 1))
    for key in (old, m):
        state, _ = write_with_prediction(state, key, one, alpha=ALPHA)
    raw = clipped = radial = empirical = state
    history = KeyHistory.collect(old[:, None])
    records = []
    for t in range(count):
        # Use M alone to pick the next direction, then replay it on all alternatives.
        w = raw[0, 1:, 0]
        e = w/np.linalg.norm(w)
        u = np.array([-e[1], e[0]])
        k = np.r_[0., np.sqrt(.75)*e+.5*u][None]
        raw = step(raw, k, -one, m, alpha=ALPHA, cost=metric(raw)).state
        clipped = limited(clipped, k, -one, m, alpha=ALPHA, rho=.9975).state
        radial = limited(radial, k, -one, m, alpha=ALPHA, rho=ALPHA).state
        result, history = history.write(empirical, k, -one, m, alpha=ALPHA)
        empirical = result.state
        levels = [np.linalg.norm(s[0, 1:, 0]) for s in (raw, clipped, radial, empirical)]
        records.append([t+1, *levels])
    return np.array(records)


if __name__ == '__main__':
    print(f'M の1回当たりの倍率の下限　{MIN_GAIN:.6f}')
    print('件数　M　上限付き L　直交成分なし R　キー集計 T')
    for t, *r in run()[[0, 7, 31, 63, 127]]:
        print(int(t), *(f'{v:.6g}' for v in r))
