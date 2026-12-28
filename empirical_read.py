"""A ridge solve on the current observed state, with no stored second moments."""
from typing import NamedTuple

import numpy as np

from trace_read import read


class BallRead(NamedTuple):
    output: np.ndarray
    clipped: np.ndarray


def bound(output):
    length = np.linalg.norm(output, axis=-1)
    return BallRead(output/np.maximum(1., length)[..., None], length > 1.)


def system(observed):
    """Return D = YY' and its average energy per value coordinate."""
    d, p = observed.shape[-2:]
    if min(d, p) < 1:
        raise ValueError('expected nonempty keys and values')
    gram = observed @ observed.swapaxes(-1, -2)
    return gram, np.trace(gram, axis1=-2, axis2=-1)/p


def solve(moment, penalty, direction):
    """Add the ridge to every diagonal before solving for the read direction."""
    regularized = moment+np.asarray(penalty)[..., None, None]*np.eye(moment.shape[-1])
    return np.linalg.solve(regularized, direction[..., None])[..., 0]


def from_system(observed, gram, penalty, direction):
    # Exactly zero Y implies zero output. A unit diagonal avoids a singular zero solve.
    query = solve(gram, np.where(penalty > 0., penalty, 1.), direction)
    return bound(read(observed, query))


def empirical_read(observed, direction):
    """Experiment 214, Z. Inputs are the observed state and the one-vector trace."""
    return from_system(observed, *system(observed), direction)
