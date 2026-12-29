"""Use four signed measurements of two independent writes to estimate noise energies."""
from typing import NamedTuple

import numpy as np


# Two reads of write 1, then two reads of write 2. All use the same clean value.
SIGNS = {'S': (1., 1., 1., 1.), 'B': (1., -1., 1., -1.), 'U': (1., 1., 1., -1.)}


class Estimate(NamedTuple):
    write: np.ndarray
    read: np.ndarray

    def physical(self):
        return Estimate(np.maximum(0., self.write), self.read)


def contrasts(design):
    """Rows have norm one and cancel the unknown signal of the selected design."""
    p = np.array([1., -1., 0., 0.])/np.sqrt(2.)
    q = np.array([0., 0., 1., -1.])/np.sqrt(2.)
    r = np.array([1., 1., -1., -1.])/2.
    if design == 'S':
        return np.stack([p, q, r])
    if design == 'B':
        return np.stack([np.full(4, .5), r, (p-q)/np.sqrt(2.)])
    if design == 'U':
        return np.stack([p, np.abs(q), np.array([1., 1., -1., 1.])/2.])
    raise ValueError('select S, B or U')


def estimate(measurements, design):
    """Last three axes are four reads, independent rows, and value coordinates.

    The read component includes every offset after the query. The unprojected
    estimate of the write component can be negative. Use physical() before
    passing estimates to a controller.
    """
    x = np.asarray(measurements, float)
    if x.ndim < 3 or x.shape[-3] != 4 or min(x.shape[-2:]) < 1 or not np.isfinite(x).all():
        raise ValueError('need four finite measurements with nonempty rows and values')
    scores = contrasts(design) @ x.reshape(*x.shape[:-2], -1)
    a, b, c = np.moveaxis((scores*scores).sum(-1)/x.shape[-2], -1, 0)
    if design == 'B':
        return Estimate((c-b)/2., (a+3.*b)/4.)
    return Estimate((2.*c-a-b)/4., (a+b)/2.)


def covariance(design, write, common, local, independent):
    """Covariance of the three contrasts for unit value dimension."""
    energies = np.asarray([write, common, local, independent], float)
    if energies.shape != (4,) or not np.all(np.isfinite(energies) & (energies >= 0.)):
        raise ValueError('need four nonnegative finite energies')
    transform = contrasts(design)
    s = np.asarray(SIGNS[design])
    within = np.kron(np.eye(2), np.ones((2, 2)))
    cov = write*within*np.outer(s, s)+common+local*within+independent*np.eye(4)
    return transform @ cov @ transform.T
