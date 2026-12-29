"""Search adjacent binary16 endpoints for small reconstruction error."""
from typing import NamedTuple

import numpy as np

from aware_round import alternatives
from empirical_read import bound
from half_query import StoredQuery, prepare, restore, store
from row_code import decompose
from trace_read import read


def norm2(x):
    return np.einsum('...i,...i->...', x, x)


class Choice(NamedTuple):
    saved: np.ndarray
    adjusted: np.ndarray
    error: np.ndarray


class Search(NamedTuple):
    """Displacements in the singular coordinates of the decoder."""
    near: np.ndarray
    step: np.ndarray
    base: np.ndarray
    moves: np.ndarray
    single: np.ndarray

    @classmethod
    def create(cls, factor, query, sigma):
        if (not factor.keep.all() or factor.left.shape[-2] != factor.right.shape[-1]
                or factor.singular.shape[-1] != factor.left.shape[-2]):
            raise ValueError('need a full rank square state')
        x, scale = np.asarray(query, float), np.asarray(sigma, float)
        s = factor.singular
        if (x.ndim < 1 or x.shape[-1] != s.shape[-1] or not np.isfinite(x).all()
                or not ((scale > 0.) & np.isfinite(scale)).all()):
            raise ValueError('need matching coefficients and positive finite noise scale')
        near, step = alternatives(x)
        gain = s+scale[..., None]**2/s
        base = read(factor.left, near-x)*gain
        moves = factor.left*(step[..., None]*gain[..., None, :])
        one = norm2(base[..., None, :]+moves)
        single = np.concatenate([norm2(base)[..., None], one], axis=-1)
        return cls(near, step, base, moves, single)

    def _choice(self, mask, error):
        if not (error <= self.single[..., 0]).all():
            raise ArithmeticError('local reconstruction worse than nearest')
        return Choice(store(self.near+self.step*mask, True), mask, error)

    def first(self):
        selected = np.argmin(self.single, -1)
        mask = np.arange(1, self.near.shape[-1]+1) == selected[..., None]
        return self._choice(mask, np.min(self.single, -1))

    def greedy(self):
        """Keep the best single switch, if any. Search only pairs that include it."""
        d = self.near.shape[-1]
        first = self.first()
        eligible = first.adjusted.any(-1)
        if d == 1 or not eligible.any():
            return first
        used = first.adjusted[eligible]
        moves = self.moves[eligible]
        others = np.broadcast_to(np.arange(d), used.shape)[~used].reshape(-1, d-1)
        rows = np.arange(len(used))
        left = self.base[eligible]+moves[used]
        pair = norm2(left[:, None]+moves[rows[:, None], others])
        pick = pair.argmin(1)
        cost = pair[rows, pick]
        improve = cost < first.error[eligible]
        used[rows, others[rows, pick]] = improve
        mask = first.adjusted.copy()
        mask[eligible] = used
        error = np.array(first.error)
        error[eligible] = np.minimum(error[eligible], cost)
        return self._choice(mask, error)

    def exhaustive(self):
        """Enumerate all pairs in lexicographic order using a Gram matrix."""
        d = self.near.shape[-1]
        first = self.first()
        if d == 1:
            return first
        i, j = np.triu_indices(d, k=1)
        cross = self.moves @ self.moves.swapaxes(-1, -2)
        pair = (self.single[..., 1:][..., i]+self.single[..., 1:][..., j]
                -self.single[..., :1]+2.*cross[..., i, j])
        # Repeated endpoints must not turn subtraction noise into a new choice.
        valid = (self.step[..., i] != 0.) & (self.step[..., j] != 0.)
        pair = np.where(valid, pair, np.inf)
        # Recheck nearly tied minima with sums of squares to avoid cancellation.
        upper = np.minimum(first.error, np.min(pair, -1))
        slack = 64*d*np.finfo(float).eps*self.single.max(-1)
        close = pair <= (upper+slack)[..., None]
        ties = (close.sum(-1)+(first.error <= upper+slack)) > 1
        if np.any(ties):
            moves = self.moves[ties]
            direct = norm2(self.base[ties][:, None]+moves[:, i]+moves[:, j])
            pair[ties] = np.where(np.isfinite(pair[ties]), direct, np.inf)
        winner = np.argmin(pair, -1)
        # Evaluate the selected pair by its actual norm even for well-separated minima.
        row = np.take_along_axis
        left = row(self.moves, i[winner][..., None, None], -2)[..., 0, :]
        right = row(self.moves, j[winner][..., None, None], -2)[..., 0, :]
        cost = norm2(self.base+left+right)
        change = (cost < first.error) & np.isfinite(np.min(pair, -1))
        columns = np.arange(d)
        mask = (columns == i[winner][..., None]) | (columns == j[winner][..., None])
        return self._choice(np.where(change[..., None], mask, first.adjusted),
                            np.where(change, cost, first.error))


class PairQuery(NamedTuple):
    """Persist one rounded state and up to one rounded coefficient vector."""
    state: np.ndarray
    sigma: float
    rule: str
    query: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False):
        if (self.rule not in ('greedy', 'exhaustive') or self.state.ndim != 3
                or self.state.shape[-1] != self.state.shape[-2]):
            raise ValueError('choose greedy or exhaustive for a square state')
        if mark and (self.query is not None or beta != 1.):
            raise ValueError('mark once at full writing rate')
        # Use the baseline for just the main state update and input checks.
        current = StoredQuery(self.state, self.sigma).write(key, value, alpha=alpha, beta=beta)
        matrix = current.state.astype(float)
        if mark:
            h = bound(read(matrix, np.asarray(key, float))).output
        elif self.query is None:
            return self._replace(state=current.state)
        else:
            h = restore(decompose(self.state.astype(float)), self.query.astype(float), self.sigma)
        factor = decompose(matrix)
        search = Search.create(factor, prepare(factor, h, self.sigma), self.sigma)
        result = search.greedy() if self.rule == 'greedy' else search.exhaustive()
        return self._replace(state=current.state, query=result.saved)

    def read(self, observed):
        return StoredQuery(self.state, self.sigma, query=self.query).read(observed)
