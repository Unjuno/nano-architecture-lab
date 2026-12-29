"""Protected writes with fixed total noise, split between residual and readout."""
from typing import NamedTuple

import numpy as np

from gate_profile import Profile, candidates
from terminal_cost import quadratic
from trace_read import dot


class Choice(NamedTuple):
    gate: np.ndarray
    response: np.ndarray
    scale: np.ndarray


class Location(NamedTuple):
    """All costs omit the same optimal old-query error without noise."""
    model: Profile
    total: float | np.ndarray
    center: np.ndarray
    perpendicular: np.ndarray
    norm: np.ndarray

    @classmethod
    def create(cls, model, total=1.):
        if not (np.ndim(total) == 0 and np.isfinite(total) and total > 0.):
            raise ValueError('need positive total noise energy')
        if np.any(model.leverage <= 0.):
            raise ValueError('a nonzero projected key is required')
        center = dot(model.cost.key, model.old_best)
        rest = model.boundary(0.)
        return cls(model, float(total), center, rest, quadratic(rest, model.cost.gram))

    def split(self, write):
        w = np.asarray(write, float)
        if not ((w >= 0.) & (w <= self.total)).all():
            raise ValueError('write noise must lie between zero and the total')
        g = self.model.cost.energy
        return g/(g+w), self.total-w

    def direction(self, choice):
        """Minimum old-query direction for a response and an assumed split."""
        _, t, scale = choice
        along = t/self.model.leverage
        return scale[..., None]*self.perpendicular+along[..., None]*self.model.response

    def choose_write(self, gate, write):
        scale, _ = self.split(write)
        p = self.model
        y = np.asarray(gate, float)
        if not ((y >= 0.) & (y <= 1.)).all():
            raise ValueError('expected a gate in [0,1]')
        change = p.leverage*y*(p.share-p.slope*y)/(1.+p.leverage*y*y)
        return Choice(*np.broadcast_arrays(y, scale*(self.center+change), scale))

    def choose_gate(self, response, write):
        _, read = self.split(write)
        p = self.model
        g = p.cost.energy
        term = response-1.+p.share
        numerator = p.remaining+g*term*p.share
        denominator = p.remaining+g*term**2+write*response**2+read
        return np.clip(np.divide(numerator, denominator, out=np.zeros_like(denominator),
                                 where=denominator > 0.), 0., 1.)

    def parts(self, choice, write):
        _, read = self.split(write)
        p = self.model
        g, q = p.cost.energy, p.leverage
        y, t, scale = choice
        new = (p.remaining*(1.-y)**2+g*(y*(t-1.+p.share)-p.share)**2
               +y*y*(read+write*t*t))
        old = (g*((t-self.center)**2/q+(1.-scale)**2*self.norm)
               +write*(t*t/q+scale**2*self.norm)+read)
        return new, old

    def value(self, choice, write):
        return sum(self.parts(choice, write))

    def optima(self, write, *, bounded=False):
        """Eliminate the direction, then check all interior gates and both ends."""
        k, read = self.split(write)
        p = self.model
        q, c, g, f, b = p.leverage, p.remaining, p.cost.energy, p.slope, p.share
        # Project the clean prediction and target off the *noisy* residual.
        # Two distinct coefficients take the place of the single clean c.
        linear = c+k*write*(b-1.)*b
        square = c+k*write*(b-1.)**2+read
        mass = k*g
        coeff = np.stack(np.broadcast_arrays(
            -linear-mass*f*b, square+mass*(f*f-q*b*b), q*(mass*f*b-2.*linear),
            2.*q*square, -q*q*linear, q*q*square), -1)
        gates = np.moveaxis(candidates(coeff), -1, 0)
        choices = self.choose_write(gates, write)
        costs = self.value(choices, write)

        def lowest(pool, scores):
            index = scores.argmin(0, keepdims=True)
            return Choice(*(np.take_along_axis(x, index, 0)[0] for x in pool))

        free = lowest(choices, costs)
        if not bounded:
            return free
        inside = (choices.response >= 0.) & (choices.response <= 1.)
        boundary = [Choice(*np.broadcast_arrays(self.choose_gate(t, write), t, k))
                    for t in (0., 1.)]
        pool = Choice(*(np.concatenate((x, lo[None], hi[None]), 0)
                        for x, lo, hi in zip(choices, *boundary, strict=True)))
        scores = np.concatenate([np.where(inside, costs, np.inf),
                                 *(self.value(x, write)[None] for x in boundary)], axis=0)
        return free, lowest(pool, scores)

    def calibrated(self, write, read):
        """Choose once with estimated energies. Evaluate under the original model."""
        w, r = np.broadcast_arrays(np.asarray(write, float), np.asarray(read, float))
        if (not np.isfinite(w+r).all() or (w < 0.).any() or (r < 0.).any()
                or ((w+r) <= 0.).any()):
            raise ValueError('nonnegative write and read energies with positive sum required')
        return self._replace(total=w+r).optima(w)

    def crossing(self):
        """Split at which fixed-response cost has zero derivative at t = 1.

        This diagnostic alone need not certify a global minimum. Compare to
        all stationary points if the proposed threshold is in range.
        """
        p = self.model
        g, q = p.cost.energy, p.leverage
        scale = (1.+self.total)**2
        return g*(q*self.total*p.share-scale*(1.-self.center))/(q+scale)

    def minimax(self):
        """Find and certify a pure minimax-regret policy, or report a failed certificate.

        The difference in endpoint regrets of an optimal policy is nonincreasing
        with assumed write noise. Equal regrets give the supporting lower bound.
        A jump across zero need not admit a pure certificate.
        """
        top = self.total
        at_left = self.value(self.optima(0.), 0.)
        at_right = self.value(self.optima(top), top)
        lo, hi = np.zeros_like(at_left), np.full_like(at_left, top)
        for _ in range(38):
            w = (lo+hi)/2.
            policy = self.optima(w)
            left = self.value(policy, 0.)-at_left
            right = self.value(policy, top)-at_right
            lo, hi = np.where(right > left, w, lo), np.where(right > left, hi, w)
        lower = self.value(policy, w)-((1.-w/top)*at_left+(w/top)*at_right)
        if (np.max(abs(left-right)) > 1.e-9 or np.max(abs(left-lower)) > 1.e-9
                or np.min(lower) < -1.e-9):
            raise ArithmeticError('minimum worst regret not certified at a supporting split')
        return policy, w, lower
