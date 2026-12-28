"""Two unit values, two full writes. The true cosine need not improve the direction."""
import numpy as np

from lab import write_with_prediction
from trace_read import dot, propagate, read


def run(rate=1., *, alignment=.8, cosine=-.6, alpha=.995):
    k = v = np.array([[1., 0.]])
    ell = np.array([[alignment, np.sqrt(1.-alignment**2)]])
    w = np.array([[cosine, np.sqrt(1.-cosine**2)]])
    state, _ = write_with_prediction(np.zeros((1, 2, 2)), k, v, alpha=alpha, beta=1.)
    recovered = dot(read(state, k), w).item()
    now, _ = write_with_prediction(state, ell, w, alpha=alpha, beta=rate)
    f = propagate(k, ell, alpha, rate)
    candidates = [f, f+rate*recovered*ell, f-dot(f, ell)[:, None]*ell]
    projected = np.concatenate([read(now, q) for q in candidates])
    norm = np.linalg.norm(projected, axis=-1, keepdims=True)
    if np.any(norm == 0.):
        raise ValueError('nonzero projections required')
    outputs = projected/norm
    return recovered, outputs, ((outputs-v)**2).sum(1)


if __name__ == '__main__':
    for beta in (.5, 1.):
        r, outputs, losses = run(beta)
        print(f'直後の書き込み率 {beta:.1f}　復元した内積 {r:.1f}')
        for name, out, error in zip(('指定の係数', '真の内積を追加', '直交成分だけ'), outputs, losses,
                                    strict=True):
            print(f'{name}　単位方向 {out.round(5)}　誤差 {error:.6f}')
