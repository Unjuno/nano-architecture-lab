"""Infer a hidden sign from projected values and a previously observed cosine magnitude."""
from typing import NamedTuple

import numpy as np

from augmented_row import AugmentedRow, axis, residual_axis, residual_cosine
from dual_code import coordinates, recover
from lab import write_with_prediction
from row_code import decompose, encode
from trace_read import dot, read


class Estimate(NamedTuple):
    hard: np.ndarray
    mode: np.ndarray
    mean: np.ndarray
    feasible: np.ndarray
    positive: np.ndarray


def infer(inner, scale, magnitude, dimension, fallback):
    """Return directions for a nearest-sign rule and a conditional mean.

    inner = <P v, w>, scale = ||(I-P)v|| ||(I-P)w||. The level is a
    hypothesized |<v,w>|. dimension is the codimension of the old row space.
    The fallback is already in residual-cosine coordinates.
    """
    ip, b, a, k, fb = np.broadcast_arrays(*[np.asarray(x, float) for x in
                                            (inner, scale, magnitude, dimension, fallback)])
    if (not (np.abs(ip) <= 1.+1.e-10).all() or not (np.abs(fb) <= 1.).all()
            or not ((0. <= a) & (a < 1.) & (0. <= b) & (b <= 1.+1.e-10)).all()
            or not (np.isfinite(k) & (k >= 1.) & (k == np.floor(k))).all()):
        raise ValueError('invalid projection, residual scale, cosine magnitude or dimension')
    residuals = np.stack([-a-ip, a-ip], -1)
    ratios = np.divide(residuals, b[..., None], out=np.zeros_like(residuals), where=b[..., None] > 0.)
    c = np.clip(ratios, -1., 1.)
    # A line intersects the sphere at two endpoints, not at every point of a segment.
    distance = np.abs(residuals)-b[..., None]
    line = k[..., None] == 1.
    possible = np.where(line, np.abs(distance) <= 1.e-9, distance <= 1.e-12)
    possible &= b[..., None] > 0.
    valid = possible.sum(-1)
    endpoints = np.where(line, np.sign(c), c)
    # Identical normalization for the two signs. Subtract logs before exponentiation.
    radial = np.maximum((1.-c)*(1.+c), np.finfo(float).tiny)
    logs = np.where(line, 0., .5*(k[..., None]-3.)*np.log(radial))
    probability = .5+.5*np.tanh(.5*(logs[..., 1]-logs[..., 0]))
    probability = np.where(valid == 1, possible[..., 1].astype(float), probability)
    probability = np.where(valid == 0, .5, probability)
    average = (1.-probability)*endpoints[..., 0]+probability*endpoints[..., 1]
    nearest = np.where(ip > 0., c[..., 1], np.where(ip < 0., c[..., 0], 0.))
    mode = np.where(probability > .5, endpoints[..., 1],
                    np.where(probability < .5, endpoints[..., 0], average))
    return Estimate(nearest, np.where(valid > 0, mode, fb),
                    np.where(valid > 0, average, fb), valid, probability)


def step_info(state, factor, probe, value, magnitude):
    g = read(state, probe)
    unit, reciprocal = residual_axis(factor, value)
    normalization = np.sqrt(1.+dot(g, g))
    inner = dot(g, value)/normalization
    scale = np.divide(1., normalization*reciprocal, out=np.zeros_like(inner), where=reciprocal > 0.)
    fallback = residual_cosine(g, value, reciprocal)
    k = value.shape[-1]-factor.keep.sum(-1)
    return unit, fallback, infer(inner, scale, magnitude, k, fallback)


class LevelRow(NamedTuple):
    """AugmentedRow plus one measured magnitude per sequence, no external correlations."""
    memory: AugmentedRow
    magnitude: np.ndarray | None = None

    def write(self, key, value, *, alpha, beta, mark=False):
        old = self.memory
        if old.query is None:
            return LevelRow(old.write(key, value, alpha=alpha, beta=beta, mark=mark))
        if mark:
            raise ValueError('only one mark')
        s = old.state
        k, v = np.asarray(key, float), np.asarray(value, float)
        if (k.shape != s.shape[:2] or v.shape != s.shape[::2] or s.shape[2] <= s.shape[1]
                or not (np.abs(dot(k, k)-1.) < 1.e-12).all()
                or not (np.abs(dot(v, v)-1.) < 1.e-12).all()
                or not 0. < alpha <= 1. or not 0. < beta < 1.):
            raise ValueError('expected unit inputs, more value than key dimensions and partial writes')
        basis = decompose(s)
        row = basis.decode(recover(s, old.query, old.sigma))
        if self.magnitude is None:
            # At the mark the value is in the row space, so the first cosine is observable.
            magnitude = np.abs(dot(row, v))
            if not (magnitude < 1.-1.e-12).all():
                raise ValueError('need a nondegenerate first cosine')
            temp = row
        else:
            magnitude = self.magnitude
            unit, _, stats = step_info(s, basis, old.probe, v, magnitude)
            temp = row+(old.amount*stats.mean)[:, None]*unit
        state = write_with_prediction(s, k, v, alpha=alpha, beta=beta)[0]
        direction, probe = axis(decompose(state), v)
        query = coordinates(state, encode(state, temp), old.sigma)
        return LevelRow(AugmentedRow(state, old.sigma, query, probe, dot(temp, direction)), magnitude)

    def read(self, observed):
        return self.memory.read(observed)
