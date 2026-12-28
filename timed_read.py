"""An optional rotation at known read times, with an externally calibrated length."""
from typing import NamedTuple

import numpy as np

from energy_read import unit_and_norm
from tilt_read import basis, observation_step
from trace_read import read


class TimedRead(NamedTuple):
    output: np.ndarray
    length: np.ndarray
    absent: np.ndarray


def rotate_at(lag, beta, sigma):
    """The fixed experiment 216 rule. Do not extrapolate beyond the tested grid."""
    if lag not in (1, 8, 32, 128) or beta not in (.5, 1.) or sigma not in (.03, .30):
        raise ValueError('unknown read time, post-mark write rate or observation noise')
    return lag == 1 or (lag in (8, 32) and (beta == 1. or sigma == .03))


def rotated(observed, first):
    delta = observation_step(observed, first.unit, first.projected)
    output, size = unit_and_norm(read(observed, first.unit-.25*delta))
    return output, first.absent | (size == 0.)


def calibrated_length(direction, reference):
    if not np.isfinite(reference) or reference <= 0.:
        raise ValueError('expected a positive reference squared norm')
    return np.minimum(1., unit_and_norm(direction)[1]/np.sqrt(reference))


def timed_read(observed, direction, reference, *, lag, beta, sigma):
    """Q. Use the pre-rotation signal for the amplitude. No other series is needed."""
    active = rotate_at(lag, beta, sigma)
    length = calibrated_length(direction, reference)
    first = basis(observed, direction)
    if active:
        unit, absent = rotated(observed, first)
    else:
        unit, absent = unit_and_norm(first.projected)[0], first.absent
    length = np.where(absent, 0., length)
    return TimedRead(unit*length[..., None], length, absent)
