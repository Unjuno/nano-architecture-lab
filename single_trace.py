"""One auxiliary vector reused across the two phases of a single marked read."""
import numpy as np

from trace_read import controls, dot, propagate


def prediction_cosine(value, prediction):
    """Return cos(value, prediction) for unit values, and zero for missing predictions."""
    scale = np.linalg.norm(prediction, axis=-1)
    return np.clip(np.divide(dot(value, prediction), scale, out=np.zeros_like(scale),
                             where=scale > 0), -1., 1.)


class SingleTrace:
    """Track pre-mark and/or post-mark correlation, assuming there is just one mark.

    Before the mark we need the cross moment with the current value. After it
    we need only the moment with the designated value. Both occupy the same array.
    """
    def __init__(self, batch, dim, *, before=True, after=True):
        self.before = before
        self.after = after
        self.vector = np.zeros((batch, dim))
        self.product = None

    @property
    def direction(self):
        return None if self.product is None else self.vector

    def push(self, key, *, corr=None, alpha, beta, mark=False):
        k, a, b = controls(key, alpha, beta)
        if self.vector.shape != k.shape:
            raise ValueError('key shape changed')
        if self.product is not None and mark:
            raise ValueError('a single trace supports only one marked write')
        need_cosine = self.before if self.product is None else self.after
        if need_cosine:
            if corr is None:
                raise ValueError('missing adjacent cosine')
            r = np.broadcast_to(corr, (len(k),))[:, None]
            if not np.all(np.abs(r) <= 1):
                raise ValueError('invalid adjacent cosine')
        if self.product is None:
            if self.before:
                self.vector[:] = r*propagate(self.vector, k, a, b)+b*k
            elif mark:
                self.vector[:] = b*k
            if mark:
                self.product = np.ones((len(k), 1))
        else:
            self.vector[:] = propagate(self.vector, k, a, b)
            if self.after:
                self.product *= r
                self.vector += self.product*b*k
