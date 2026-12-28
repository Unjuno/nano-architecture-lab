"""Keep a key-space coefficient for estimating the next adjacent cosine."""
from typing import NamedTuple

import numpy as np

from trace_read import dot, read


class Probe(NamedTuple):
    code: np.ndarray
    alignment_squared: np.ndarray


def quotient(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=y > 0.)


def encode(coefficient, power, width):
    """Store only the scaled code between writes. Power is for diagnostics."""
    a2 = np.clip(power, 0., 1.)
    denominator = a2+2.*(1.-a2)/(width-1)
    return Probe(coefficient/denominator[..., None], a2)


def probes(state, key, value, *, refine=True):
    """Project value onto the last read, optionally adding one residual direction.

    state is the clean post-write matrix and key and value are from the same
    write. Inputs can have arbitrary matching batch axes. Retain only the code
    of the chosen probe until the next incoming value is available.
    """
    width = state.shape[-1]
    if (width < 2 or key.shape != state.shape[:-1]
            or value.shape != (*state.shape[:-2], width)):
        raise ValueError('need matching batches of keys, states and values with width >= 2')
    y = read(state, key)
    size = dot(y, y)
    scale = quotient(dot(value, y), size)
    code = key*scale[..., None]
    approximation = y*scale[..., None]
    first = encode(code, dot(approximation, approximation), width)
    if not refine:
        return first, None

    # S' S r supplies a second direction. Work in key coordinates so that
    # the new coefficient has the same size as the original one.
    residual = value-approximation
    correction = np.einsum('...ij,...j->...i', state, residual)
    second = read(state, correction)
    remove = quotient(dot(y, second), size)
    correction -= key*remove[..., None]
    second -= y*remove[..., None]
    power = dot(second, second)
    use = (dot(residual, residual) > 1e-24) & (power > 1e-24)
    step = np.where(use, quotient(dot(second, residual), power), 0.)
    refined = code+correction*step[..., None]
    total = dot(approximation, approximation)+step**2*power
    return first, encode(refined, total, width)


def estimate(state, code, incoming):
    """Use the matrix from the preceding write, before inserting incoming."""
    return np.clip(dot(read(state, code), incoming), -1., 1.)
