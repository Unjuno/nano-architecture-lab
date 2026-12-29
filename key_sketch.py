"""One-pass low-rank second moments for writes protecting a single key."""
from typing import NamedTuple

import numpy as np

from guarded_write import _normal_component, _vectors


class KeySketch(NamedTuple):
    """Store W only. W W^T never exceeds the uncompressed sum of outer products."""

    factor: np.ndarray
    count: int

    @classmethod
    def empty(cls, batch, dim, rank):
        if not (batch >= 1 and dim >= 2 and 1 <= rank <= dim):
            raise ValueError('expected positive batch and rank no larger than the key dimension')
        return cls(np.zeros((batch, dim, rank)), 0)

    def append(self, key):
        """Drop the smallest singular direction after appending one unit column."""
        x = np.asarray(key, float)
        if (x.shape != self.factor.shape[:2] or
                not (abs(np.sum(x*x, axis=1)-1.) <= 1.e-12).all()):
            raise ValueError('expected one unit key for each sketch')
        r = self.factor.shape[-1]
        if self.count < r:
            w = self.factor.copy()
            w[..., self.count] = x
        else:
            columns = np.concatenate([self.factor, x[..., None]], 2)
            u, s, _ = np.linalg.svd(columns, full_matrices=False)
            w = u[:, :, :r]*s[:, None, :r]
        return KeySketch(w, self.count+1)

    def fraction(self):
        if not self.count:
            raise ValueError('no keys collected')
        return np.sum(self.factor**2, axis=(1, 2))/self.count

    def direction(self, key, anchor, *, control='truncate'):
        """Solve in the retained subspace, without constructing a d by d matrix.

        'fill' spreads discarded mass isotropically. 'isotropic' keeps the trace
        of 'truncate' but discards all directional information.
        """
        k, m = _vectors(key, anchor)
        if k.shape != self.factor.shape[:2] or not self.count:
            raise ValueError('need one nonempty history per key')
        if control not in ('truncate', 'fill', 'isotropic'):
            raise ValueError('unknown second-moment control')
        _, d, r = self.factor.shape
        p = _normal_component(k, m)
        if control == 'isotropic':
            gamma = (.25+.75*self.fraction())/d
            return p/(gamma+np.sum(p*p, axis=1))[:, None]
        gamma = np.full(len(k), .25/d)
        if control == 'fill':
            gamma += .75/d*np.maximum(0., 1.-self.fraction())
        along = np.sum(self.factor*m[..., None], 1)
        w = (self.factor-m[..., None]*along[:, None])*np.sqrt(.75/self.count)
        q = w.swapaxes(1, 2)
        coefficient = np.linalg.solve(q @ w+gamma[:, None, None]*np.eye(r), q @ p[..., None])
        x = (p-(w @ coefficient)[..., 0])/gamma[:, None]
        x = _normal_component(x, m)
        return x/(1.+np.sum(x*p, axis=1, keepdims=True))
