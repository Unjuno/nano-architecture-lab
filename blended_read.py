"""Mix two bounded readouts after projecting one query onto the latest key's complement."""
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

from energy_read import compact_read
from projected_energy import ProjectedEnergyMemory
from routed_memory import orthogonal
from trace_read import dot


class BlendedRead(NamedTuple):
    output: np.ndarray
    weight: np.ndarray
    absent_original: np.ndarray
    absent_projected: np.ndarray


def convex(original, projected, weight):
    w = np.broadcast_to(np.asarray(weight, float), original.shape[:-1])
    if not ((0. <= w) & (w <= 1.)).all():
        raise ValueError('expected weights in [0, 1]')
    return (1.-w[..., None])*original+w[..., None]*projected


def mix(observed, direction, key, weight):
    t = compact_read(observed, direction)
    p = compact_read(observed, orthogonal(direction, key))
    w = np.broadcast_to(np.asarray(weight, float), t.length.shape)
    return BlendedRead(convex(t.output, p.output, w), w, t.absent, p.absent)


def coefficients(original, projected, target):
    """Loss(w) = loss(0) - 2*r*w + d*w**2 for w in [0,1]."""
    diff = projected-original
    return dot(target-original, diff), dot(diff, diff)


def fit(r, d):
    """Use means over the same observations. Near-identical outputs use the midpoint."""
    if not (np.isfinite(r) and np.isfinite(d) and d >= 0.):
        raise ValueError('invalid quadratic coefficients')
    return .5 if d <= 1.e-12 else float(np.clip(r/d, 0., 1.))


def load(path):
    with Path(path).open(newline='') as stream:
        rows = csv.DictReader(stream)
        table = {}
        for row in rows:
            key = float(row['sigma']), float(row['beta']), row['lag']
            w = float(row['weight'])
            if key in table or not 0. <= w <= 1.:
                raise ValueError('duplicate entry or invalid mixing weight')
            table[key] = w
    return table


def lookup(table, sigma, gate, lag):
    # Use the shortest round-trip decimal for float32 levels supplied in a batch.
    rates = np.asarray(gate)
    if rates.dtype == np.float32:
        rates = rates.astype(str).astype(float)
    if isinstance(sigma, np.float32):
        sigma = float(str(sigma))
    try:
        out = np.array([table[float(sigma), float(b), str(lag)] for b in rates.ravel()])
    except KeyError as e:
        raise ValueError('no calibration for requested noise, write rate and lag') from e
    if not ((0. <= out) & (out <= 1.)).all():
        raise ValueError('invalid mixing weight')
    return out.reshape(rates.shape)


class BlendedMemory(ProjectedEnergyMemory):
    """One trace and a shared weight table. Requests outside the table are rejected."""
    def __init__(self, batch, key_dim, value_dim, *, table, sigma, timed=True):
        super().__init__(batch, key_dim, value_dim)
        self.table = table
        self.sigma = sigma
        self.timed = timed
        self.lag = None

    def step(self, key, value, *, alpha, beta, mark=False, query=False, noise=None):
        next_lag = 0 if mark else self.lag+1 if self.lag is not None else None
        if query:
            if mark or next_lag is None:
                raise ValueError('query only after the marked write')
            weight = lookup(self.table, self.sigma, beta, next_lag if self.timed else 'all')
            if noise is not None:
                noise = np.asarray(noise, dtype=float)
                if noise.shape != self.state.shape or not np.isfinite(noise).all():
                    raise ValueError('expected finite noise matching the observed state')
        elif noise is not None:
            raise ValueError('noise requires a query')
        super().step(key, value, alpha=alpha, beta=beta, mark=mark)
        self.lag = next_lag
        if query:
            y = self.state if noise is None else self.state+noise
            return mix(y, self._memory.trace.direction, np.asarray(key, float), weight)
        return None
