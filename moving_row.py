"""One turning row direction determines clean projection loss under a single write."""
from typing import NamedTuple

import numpy as np


def dot(x, y):
    return np.einsum('...j,...j->...', x, y)


class Rotation(NamedTuple):
    axis: np.ndarray
    scale: np.ndarray
    basis: np.ndarray

    def outside(self, v):
        coordinates = self.basis.swapaxes(-1, -2) @ v[..., None]
        return v-(self.basis @ coordinates)[..., 0]

    def loss(self, target, new, *, alpha, beta):
        """Squared distance to the new row space for an old in-span target.

        The incoming value only turns the row along axis. A zero replacement
        drops the axis. Exact rank changes require exact zero arithmetic.
        """
        z = alpha*(1.-beta)*self.scale+beta*dot(self.axis, new)
        outside = self.outside(new)
        radius2 = beta**2*dot(outside, outside)
        denom = z*z+radius2
        missing = np.divide(radius2, denom, out=np.ones_like(denom), where=denom > 0.)
        return dot(self.axis, target)**2*missing

    def full_worse_probability(self, alignment, corr, *, alpha):
        """Conditional probability of larger loss at beta=1 than at beta=0.5.

        Requires a full marked write, isotropic tangent innovations and
        nondegenerate incoming cosine. Includes the deterministic axis case.
        """
        if abs(corr) >= 1. or not np.all(np.abs(alignment) <= 1.):
            raise ValueError('require a nondegenerate cosine and valid key alignment')
        projection = self.scale*alignment
        center = self.scale*(alpha/2.+corr*alignment)
        spread = np.sqrt((1.-corr*corr)*np.maximum(0., 1.-projection**2))
        argument = np.divide(center, spread, out=np.zeros_like(spread), where=spread > 0.)
        result = tangent_cdf(self.axis.shape[-1], argument)
        return np.where(projection == 0., 0., np.where(spread == 0., center > 0., result))


def rotation(state, key):
    """Assume full row rank, d < p, a unit key, and a positive retention rate."""
    state, key = np.asarray(state, float), np.asarray(key, float)
    d, p = state.shape[-2:]
    if p <= d or key.shape != state.shape[:-1]:
        raise ValueError('expected matching key and wide matrix')
    if not (np.abs(dot(key, key)-1.) < 1.e-10).all():
        raise ValueError('expected a unit key')
    basis, r = np.linalg.qr(state.swapaxes(-1, -2), mode='reduced')
    diagonal = np.abs(r.diagonal(axis1=-2, axis2=-1))
    if not (diagonal > 1.e-12*diagonal.max(axis=-1, keepdims=True)).all():
        raise ValueError('expected full row rank')
    coordinates = np.linalg.solve(r.swapaxes(-1, -2), key[..., None])[..., 0]
    scale = 1./np.linalg.norm(coordinates, axis=-1)
    axis = (basis @ (coordinates*scale[..., None])[..., None])[..., 0]
    return Rotation(axis, scale, basis)


def tangent_cdf(p, z):
    """First coordinate on the unit sphere in R^(p-1), by integrating cos^(p-3)."""
    if p < 3:
        raise ValueError('need a continuous tangent coordinate')
    x = np.clip(np.asarray(z, float), -1., 1.)
    c = np.sqrt(np.maximum(0., 1.-x*x))
    n = (p-3) % 2
    integral = x.copy() if n else np.arcsin(x)
    total = 1. if n else np.pi/2.
    for j in range(n+2, p-2, 2):
        integral = (x*c**(j-1)+(j-1)*integral)/j
        total *= (j-1)/j
    return np.clip(.5+.5*integral/total, 0., 1.)


def peak_rate(alignment, corr, *, alpha):
    """Rate maximizing conditional mean projection loss, d >= 4, p > d, mark at one."""
    return alpha/(alpha+np.maximum(0., -alignment*corr))
