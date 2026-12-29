"""Protected writes with compressed histories on one or both sides of a mark."""
from typing import NamedTuple

import numpy as np

from key_sketch import KeySketch


def amplify(prefix, copies):
    """Multiply all retained prefix mass without replaying discarded directions."""
    if (not isinstance(copies, (int, np.integer)) or isinstance(copies, (bool, np.bool_))
            or copies < 1 or prefix.count < 1):
        raise ValueError('need a positive integer weight and a nonempty prefix')
    return KeySketch(prefix.factor*np.sqrt(float(copies)), prefix.count*int(copies))


class DatedSketch(NamedTuple):
    """Two disjoint sketches with separate column budgets. Omit the marked key."""

    earlier: KeySketch
    later: KeySketch

    @classmethod
    def start(cls, prefix, rank):
        if prefix.count < 1:
            raise ValueError('empty prefix')
        return cls(prefix, KeySketch.empty(*prefix.factor.shape[:2], rank))

    def append(self, key):
        return DatedSketch(self.earlier, self.later.append(key))

    def combined(self, *, copies=1, share=None):
        """Build a temporary factor for the solve only. No joint truncation."""
        first = amplify(self.earlier, copies)
        second = self.later
        count = first.count+second.count
        if share is not None:
            if copies != 1 or not np.isscalar(share) or not (0. <= share <= 1.):
                raise ValueError('choose either a fixed share in [0,1] or multiplicity')
            if second.count:
                first = KeySketch(first.factor*np.sqrt(share*count/first.count), first.count)
                second = KeySketch(second.factor*np.sqrt((1.-share)*count/second.count), second.count)
        return KeySketch(np.concatenate([first.factor, second.factor], axis=2), count)

    def direction(self, key, anchor, *, copies=1, share=None):
        return self.combined(copies=copies, share=share).direction(key, anchor)


def regret_bound(key, z, sketch):
    """Per-key bound relative to the untruncated rule with identical date weights.

    The inputs are a key, the direction that minimizes the compressed objective,
    and its temporary or persistent sketch. This is not a bound on retrieval loss.
    """
    d = sketch.factor.shape[1]
    lost = np.maximum(0., 1.-sketch.fraction())
    rho = 3.*d*lost
    return rho**2/(1.+rho)*np.maximum(0., np.sum(key*z, axis=1))
