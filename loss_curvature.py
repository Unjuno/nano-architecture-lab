"""Local regret for a protected write and its latest gate. See docs/loss_curvature.md."""
from typing import NamedTuple

import numpy as np


class Curvature(NamedTuple):
    """Negative Hessian of the minimized error with respect to the two energies."""
    ww: np.ndarray
    wo: np.ndarray
    oo: np.ndarray

    def quadratic(self, dw, do):
        """Second-order loss from assuming energies shifted by (dw, do)."""
        return .5*self.ww*dw**2+self.wo*dw*do+.5*self.oo*do**2


def curvature(location, write, optimum):
    """Differentiate the profiled optimum on its current smooth branch.

    At a gate endpoint use the one-branch formula with the gate fixed. The
    approximation makes no claim at ties, a change of branch or a flat optimum.
    """
    y, t, scale = optimum
    _, output = location.split(write)
    p = location.model
    g = p.cost.energy
    b = 1.-g*p.share
    a = g+2.*b-1.
    mass = g+write
    weight = 1./p.leverage+y*y
    # Slope of the best response t at fixed gate y, and of the exposure A.
    dt = (1.-b+2.*y*(a-b-mass*t))/(mass*weight)
    exposure = weight*t*t+scale**2*location.norm
    slope = 2.*t*(weight*dt+y*t)
    # Gate curvature after minimizing over all feasible write directions.
    h = 2.*(a+2.*(b-a)*t+mass*t*t+output-mass*weight*dt*dt)
    free = (y > 0.) & (y < 1.)
    if np.any(free & (h <= 0.)) or not np.isfinite(h).all():
        raise ArithmeticError('gate lacks a regular local minimum')
    inv = np.divide(1., h, out=np.zeros_like(h), where=free)
    return Curvature(2.*exposure/mass+slope*slope*inv, 2.*y*slope*inv, 4.*y*y*inv)


def prediction(matrix, common, independent, rows, dimension):
    """Population quadratic D minus F predictions, before truncating estimates.

    common and independent are absolute energies on the output side.
    X (crossing) and K (true output energy) have the same prediction.
    """
    if (not isinstance(rows, int) or not isinstance(dimension, int) or rows < 1
            or dimension < 1 or not np.isfinite([common, independent]).all()
            or common < 0. or independent < 0.):
        raise ValueError('expected nonnegative energies and positive row and value counts')
    factor = common*independent/(4.*rows*dimension)
    x = factor*matrix.ww
    interaction = -2.*factor*matrix.wo
    return x+interaction, x, x, interaction
