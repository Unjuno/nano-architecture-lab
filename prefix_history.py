"""Weight earlier keys by multiplicity or by a fixed share of the cost."""
from typing import NamedTuple

import numpy as np

from guarded_write import step
from key_history import KeyHistory


def repeated(prefix, copies):
    """Give each original key more mass without storing any repeated keys."""
    if (not isinstance(copies, (int, np.integer)) or isinstance(copies, bool)
            or copies < 1 or prefix.count < 1):
        raise ValueError('need a nonempty history and a positive integer multiplicity')
    return KeyHistory(copies*prefix.outer_sum, int(copies)*prefix.count)


class FixedShare(NamedTuple):
    """Separate moments before and after a mark. The mark itself is excluded."""

    earlier: KeyHistory
    later: KeyHistory | None
    share: float

    @classmethod
    def start(cls, prefix, share):
        if prefix.count < 1 or not np.isscalar(share) or not (0. <= share <= 1.):
            raise ValueError('need a prefix and a probability')
        return cls(prefix, None, float(share))

    def cost(self):
        fixed = self.earlier.cost()
        if self.later is None:
            return fixed
        return self.share*fixed+(1.-self.share)*self.later.cost()

    def append(self, key):
        key = np.asarray(key, float)
        if key.shape != self.earlier.outer_sum.shape[:2]:
            raise ValueError('incompatible key')
        history = (KeyHistory.collect(key[:, None]) if self.later is None
                   else self.later.append(key))
        return FixedShare(self.earlier, history, self.share)

    def write(self, state, key, value, anchor, *, alpha=1.):
        updated = step(state, key, value, anchor, alpha=alpha, cost=self.cost())
        return updated, self.append(key)
