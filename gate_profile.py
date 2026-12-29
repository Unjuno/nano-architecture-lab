"""Joint terminal control of a protected delta write and the latest output gate."""
from typing import NamedTuple

import numpy as np

from query_moments import outer, times
from terminal_cost import TerminalCost, quadratic
from trace_read import dot


def candidates(coefficients):
    """Stationary points in [0,1] and endpoints, batched with a final candidate axis."""
    flat = coefficients.reshape(-1, 6)
    roots = np.zeros((len(flat), 7))
    roots[:, 1] = 1.
    for dest, row in zip(roots, flat, strict=True):
        scale = np.max(abs(row))
        if scale == 0.:
            continue
        points = np.polynomial.polynomial.polyroots(row/scale)
        # Include projections of complex roots as harmless feasible probes.
        dest[2:2+len(points)] = np.clip(points.real, 0., 1.)
    return roots.reshape(*coefficients.shape[:-1], 7)


class Profile(NamedTuple):
    cost: TerminalCost
    old_best: np.ndarray
    response: np.ndarray
    leverage: np.ndarray
    share: np.ndarray
    remaining: np.ndarray
    slope: np.ndarray

    @classmethod
    def create(cls, state, history, key, anchor, *, alpha, corr):
        cost = TerminalCost.from_history(state, history, key, anchor, alpha=alpha, corr=corr)
        fixed = outer(anchor, anchor)
        plane = np.eye(key.shape[-1])-fixed
        lhs = plane @ cost.gram @ plane+fixed
        if not (np.linalg.eigvalsh(lhs)[..., 0] > 0.).all():
            raise ValueError('past action must be positive definite on the allowed plane')
        # Two solves, for the optimum on old queries alone and response to the new key.
        rhs = np.stack(np.broadcast_arrays(-cost.cross/cost.energy[..., None], key), -1)
        solution = plane @ np.linalg.solve(lhs, plane @ rhs)
        old, response = solution[..., 0], solution[..., 1]
        q = dot(key, response)
        if (q < -1.e-10).any():
            raise ArithmeticError('negative projected leverage')
        q = np.maximum(0., q)
        # Decompose v into B e and the orthogonal remainder in mean square.
        b = alpha*dot(corr*state.recent, key)
        share = (1.-b)/cost.energy
        remaining = 1.-cost.energy*share**2
        if (remaining < -1.e-10).any():
            raise ArithmeticError('inconsistent second moments')
        slope = dot(key, old)-1.+share
        return cls(cost, old, response, q, share, np.maximum(0., remaining), slope)

    def direction(self, gate):
        y = np.asarray(gate, float)
        if not ((y >= 0.) & (y <= 1.)).all():
            raise ValueError('a gate in [0,1] is required')
        delta = y*(self.share-y*self.slope)/(1.+self.leverage*y*y)
        return self.old_best+delta[..., None]*self.response

    def gate(self, direction, sigma):
        g = self.cost.energy
        current = dot(self.cost.key, direction)-1.+self.share
        p = self.remaining+g*current*self.share
        s = self.remaining+g*current**2+np.asarray(sigma, float)**2
        return np.clip(np.divide(p, s, out=np.zeros_like(s), where=s > 0.), 0., 1.)

    def latest(self, direction, gate, sigma):
        y = np.asarray(gate, float)
        current = dot(self.cost.key, direction)-1.+self.share
        return (self.remaining*(1.-y)**2+self.cost.energy*(y*current-self.share)**2
                +(np.asarray(sigma, float)*y)**2)

    def old_excess(self, direction):
        return self.cost.energy*quadratic(direction-self.old_best, self.cost.gram)

    def value(self, gate, sigma):
        """Exclude the optimized old-query constant and the noise paid on past queries."""
        y = np.asarray(gate, float)
        return (self.remaining*(1.-y)**2+(np.asarray(sigma, float)*y)**2
                +self.cost.energy*(self.slope*y-self.share)**2/(1.+self.leverage*y*y))

    def stationary(self, sigma):
        noise = np.asarray(sigma, float)
        if not (np.isfinite(noise) & (noise >= 0.)).all():
            raise ValueError('a nonnegative finite noise scale is required')
        q, c, g, f, b = self.leverage, self.remaining, self.cost.energy, self.slope, self.share
        h = c+noise**2
        coefficients = np.stack(np.broadcast_arrays(
            -c-g*f*b, h+g*(f*f-q*b*b), q*(g*f*b-2.*c), 2.*q*h, -q*q*c, q*q*h), -1)
        return np.moveaxis(candidates(coefficients), -1, 0)

    def boundary(self, target):
        """Best direction on old queries with a required response k^T z = target."""
        t = np.asarray(target, float)
        q = self.leverage
        if (q <= 0.).any():
            raise ValueError('fixed-response solve needs a nonzero projected key')
        delta = (t-dot(self.old_best, self.cost.key))/q
        return self.old_best+delta[..., None]*self.response

    def optima(self, sigma):
        """Unrestricted joint optimum and optimum with 0 <= k^T z <= 1."""
        noise = np.asarray(sigma, float)
        gates = self.stationary(noise)
        loss = self.value(gates, noise)
        gate = np.take_along_axis(gates, loss.argmin(0, keepdims=True), 0)[0]
        # At an interior constrained optimum both derivatives must still vanish.
        directions = self.direction(gates)
        impact = dot(directions, self.cost.key)
        restricted = np.where((impact >= 0.) & (impact <= 1.), loss, np.inf)
        index = restricted.argmin(0, keepdims=True)
        best_y = np.take_along_axis(gates, index, 0)[0]
        best_z = self.direction(best_y)
        best_loss = restricted.min(0)
        for target in (0., 1.):
            z = self.boundary(target)
            y = self.gate(z, noise)
            candidate = self.latest(z, y, noise)+self.old_excess(z)
            update = candidate < best_loss
            best_y = np.where(update, y, best_y)
            best_z = np.where(update[..., None], z, best_z)
            best_loss = np.minimum(best_loss, candidate)
        return gate, best_y, best_z
