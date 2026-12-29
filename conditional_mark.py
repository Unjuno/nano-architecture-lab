"""Start causal second moments from the clean state and one value at a mark."""
from typing import NamedTuple

import numpy as np

from empirical_read import bound, solve
from marked_product import ProductTrace, initialize
from previous_probe import estimate
from query_moments import StateMoments
from trace_read import dot, read


class ConditionalMark(NamedTuple):
    """Gram, current and marked cross moments, and a scalar correlation product.

    Use known future-step cosines as they arrive for exact moments, or estimated
    ones for a plug-in read. All batch dimensions precede the key dimension.
    """

    moments: StateMoments
    cross: np.ndarray
    product: np.ndarray

    @classmethod
    def mark(cls, state, value):
        s, v = np.asarray(state, float), np.asarray(value, float)
        if (s.ndim < 2 or min(s.shape[-2:]) < 1 or s.shape[-1] < 2
                or v.shape != s.shape[:-2]+s.shape[-1:] or not np.isfinite(s).all()
                or not (abs(dot(v, v)-1.) < 1.e-12).all()):
            raise ValueError('expected a clean state and matching unit value')
        q = initialize(s, v)
        return cls(StateMoments(s @ s.swapaxes(-1, -2), q), q, np.ones(q.shape[:-1]+(1,)))

    def advance(self, key, *, alpha, beta, corr):
        """Broadcast scalar gates and cosine over the joint batch of key and history."""
        key = np.asarray(key, float)
        if (key.ndim < 1 or key.shape[-1] != self.cross.shape[-1]
                or not (abs(dot(key, key)-1.) < 1.e-12).all()):
            raise ValueError('expected matching unit keys')
        shape = np.broadcast_shapes(key.shape[:-1], self.cross.shape[:-1],
                                    np.shape(alpha), np.shape(beta), np.shape(corr))
        a, b, r = [np.broadcast_to(np.asarray(x, float), shape)[..., None]
                   for x in (alpha, beta, corr)]
        if not (((a >= 0.) & (a <= 1.) & (b >= 0.) & (b <= 1.) & (abs(r) <= 1.)).all()):
            raise ValueError('gates must be in [0, 1] and cosines in [-1, 1]')
        z = b*key
        updated = self.moments.advance(key, z, alpha=a, corr=r)
        product = self.product*r
        q = a*(self.cross-z*dot(key, self.cross)[..., None])+z*product
        return ConditionalMark(updated, q, product)

    def coefficient(self, sigma):
        """Solve for the read coefficient before the observation noise is drawn."""
        if np.ndim(sigma) != 0 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError('need a positive finite noise scale')
        return solve(self.moments.gram, sigma**2, self.cross)


class MomentMemory(NamedTuple):
    """One practical version uses a probe for the most recent cosine.

    The trace stores the main state, q, the cosine product and a probe. Only a
    symmetric second moment and a current cross moment need to be added to it.
    """

    trace: ProductTrace
    moments: StateMoments | None = None

    def write(self, key, value, *, alpha, beta, mark=False, refine=True):
        step = self.trace.write(key, value, alpha=alpha, beta=beta, mark=mark, refine=refine)
        if mark:
            moments = StateMoments(step.state @ step.state.swapaxes(-1, -2), step.direction)
        elif self.moments is None:
            if step.direction is not None:
                raise ValueError('must initialize the moments at the marked write')
            return MomentMemory(step)
        else:
            k = np.asarray(key, float)
            corr = estimate(self.trace.state, self.trace.code, np.asarray(value, float))
            a, b = [np.broadcast_to(x, (len(k),))[:, None] for x in (alpha, beta)]
            moments = self.moments.advance(k, b*k, alpha=a, corr=corr[:, None])
        return MomentMemory(step, moments)

    def coefficient(self, sigma):
        if self.moments is None:
            raise ValueError('no marked value')
        return ConditionalMark(self.moments, self.trace.direction, self.trace.product).coefficient(sigma)

    def read(self, observed, *, sigma):
        observed = np.asarray(observed, float)
        if observed.shape != self.trace.state.shape or not np.isfinite(observed).all():
            raise ValueError('expected a finite observation matching the main state')
        return bound(read(observed, self.coefficient(sigma))).output
