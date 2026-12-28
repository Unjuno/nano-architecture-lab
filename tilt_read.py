"""One projected step using two extra matrix-vector products at read time."""
from typing import NamedTuple

import numpy as np

from energy_read import unit_and_norm
from trace_read import dot, read


class Basis(NamedTuple):
    unit: np.ndarray
    projected: np.ndarray
    output: np.ndarray
    length: np.ndarray
    absent: np.ndarray


class Tilt(NamedTuple):
    fixed: np.ndarray
    adjusted: np.ndarray
    cosine: np.ndarray
    adjusted_length: np.ndarray
    absent: np.ndarray


def basis(observed, direction):
    """E_R with its first matrix-vector product retained for the direction step."""
    unit, signal = unit_and_norm(direction)
    projected = read(observed, unit)
    output, size = unit_and_norm(projected)
    absent = (signal == 0.) | (size == 0.)
    length = np.divide(np.minimum(signal, size), size, out=np.zeros_like(size), where=~absent)
    return Basis(unit, projected, length[..., None]*output, length, absent)


def _correction(unit, applied, energy, average):
    scale = (energy+average)[..., None]
    residual = applied-energy[..., None]*unit
    return np.divide(residual, scale, out=np.zeros_like(residual), where=scale > 0.)


def observation_step(observed, unit, projected=None):
    """Compute the scaled component of YY' u perpendicular to u without forming YY'."""
    if projected is None:
        projected = read(observed, unit)
    applied = np.einsum('...ij,...j->...i', observed, projected)
    mean = np.einsum('...ij,...ij->...', observed, observed)/observed.shape[-2]
    return _correction(unit, applied, dot(projected, projected), mean)


def moment_step(moment, unit):
    """Diagnostic control using the conditional second moment in place of YY'."""
    applied = np.einsum('...ij,...j->...i', moment, unit)
    return _correction(unit, applied, dot(unit, applied),
                       np.trace(moment, axis1=-2, axis2=-1)/moment.shape[-1])


def turn(observed, direction, first, step, coefficient):
    """Use the proposed query at either the original or the recalculated length."""
    if not np.isfinite(coefficient):
        raise ValueError('expected a finite step coefficient')
    query, _ = unit_and_norm(first.unit-coefficient*step)
    unit, size = unit_and_norm(read(observed, query))
    signal = np.maximum(0., dot(direction, query))
    absent = first.absent | (size == 0.)
    adjusted = np.divide(np.minimum(signal, size), size, out=np.zeros_like(size), where=~absent)
    return Tilt(first.length[..., None]*unit, adjusted[..., None]*unit,
                dot(first.unit, query), adjusted, absent)


def tilt_read(observed, direction, coefficient):
    """Use only the observed state Y, trace q and one global coefficient."""
    first = basis(observed, direction)
    step = observation_step(observed, first.unit, first.projected)
    return turn(observed, direction, first, step, coefficient)
