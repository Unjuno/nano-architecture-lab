"""Read a marked value using only vectors as auxiliary memory."""
import numpy as np


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def controls(key, alpha, beta):
    k = np.asarray(key, dtype=float)
    if k.ndim != 2 or not np.isfinite(k).all():
        raise ValueError('expected a batch of finite keys')
    a, b = [np.broadcast_to(x, (len(k),))[:, None] for x in (alpha, beta)]
    if not (np.all((0 <= a) & (a <= 1)) and np.all((0 <= b) & (b <= 1))):
        raise ValueError('gates must lie in [0, 1]')
    return k, a, b


def propagate(x, k, a, b):
    return a*(x-b*k*dot(k, x)[:, None])


class WriteDirection:
    """Coefficient of the marked write in the current state, one vector per key path."""
    def __init__(self):
        self.direction = None

    def push(self, key, *, alpha, beta, mark=False):
        k, a, b = controls(key, alpha, beta)
        if mark:
            self.direction = b*k
        elif self.direction is not None:
            if self.direction.shape != k.shape:
                raise ValueError('key shape changed')
            self.direction = propagate(self.direction, k, a, b)


class CorrelatedDirection:
    """E[S v_marked] from known adjacent cosines, two vectors and one scalar per path."""
    def __init__(self, batch, dim):
        self.current = np.zeros((batch, dim))
        self.direction = None
        self.product = np.ones((batch, 1))

    def push(self, key, *, corr, alpha, beta, mark=False):
        k, a, b = controls(key, alpha, beta)
        if k.shape != self.current.shape:
            raise ValueError('key shape changed')
        r = np.broadcast_to(corr, (len(k),))[:, None]
        if not np.all(np.abs(r) <= 1):
            raise ValueError('invalid cosine')
        self.current = r*propagate(self.current, k, a, b)+b*k
        if mark:
            self.direction = self.current.copy()
            self.product.fill(1.)
        elif self.direction is not None:
            self.product *= r
            self.direction = propagate(self.direction, k, a, b)+self.product*b*k


def read(state, direction):
    if direction is None:
        raise ValueError('no marked write')
    return np.einsum('...ij,...i->...j', state, direction)


def reorient(state, direction, raw):
    """Use the proposed direction at the length of the ordinary read. Return fallback flags."""
    proposal = read(state, direction)
    length = np.linalg.norm(proposal, axis=-1)
    ordinary = np.linalg.norm(raw, axis=-1)
    ratio = np.divide(ordinary, length, out=np.zeros_like(ordinary), where=length > 0)
    return np.where((length == 0)[..., None], raw, ratio[..., None]*proposal), length == 0
