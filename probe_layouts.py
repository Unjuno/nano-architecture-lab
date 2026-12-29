"""Two writes and four reads, split 2+2 or 3+1. See docs/probe_layouts.md."""
import numpy as np

from four_probes import Estimate

# A plus/minus pair is required within a write, as is a pair with equal signs.
# U reads write 2 in reverse order relative to experiment 254.
READS = {'U': ((0, 0, 1, 1), (1, 1, -1, 1)),
         'F': ((0, 0, 0, 1), (1, 1, -1, 1)),
         'D': ((0, 0, 0, 1), (1, 1, -1, -1))}


def basis(mode):
    """Map raw readings to the differences P, A, B. P is independent of A, B."""
    if mode not in READS:
        raise ValueError('select U, F, or D')
    p = np.array([1., -1., 0., 0.])/np.sqrt(2.)
    if mode == 'U':
        return np.stack([p, [0., 0., .5, .5], [-.5, -.5, -.5, .5]])
    return np.stack([p, [.25, .25, .5, 0.], [.25, .25, -.5, -READS[mode][1][-1]]])


def estimate(measurements, mode):
    """Unclipped energies. The last axes are four readings, rows, coordinates."""
    x = np.asarray(measurements, dtype=float)
    if x.ndim < 3 or x.shape[-3] != 4 or min(x.shape[-2:]) < 1 or not np.isfinite(x).all():
        raise ValueError('need four finite measurements with nonempty rows and values')
    contrasts = basis(mode) @ x.reshape(*x.shape[:-2], -1)
    p, a, b = np.moveaxis(np.sum(contrasts**2, -1)/x.shape[-2], -1, 0)
    u, v = (.5, .5) if mode == 'U' else (1., .625)
    return Estimate((b-a-u*p)/2., a+v*p)


def sources(mode, energies):
    """Map nine independent unit-energy source vectors to the four readings."""
    if mode not in READS:
        raise ValueError('select U, F, or D')
    x = np.asarray(energies, dtype=float)
    if x.shape != (4,) or not np.all(np.isfinite(x) & (x >= 0.)):
        raise ValueError('need four nonnegative finite energies')
    w, c, h, r = np.sqrt(x)
    design = np.zeros((4, 9))
    for j, (write, sign) in enumerate(zip(*READS[mode], strict=True)):
        design[j, write] = sign*w
        design[j, 2] = c
        design[j, 3+write] = h
        design[j, 5+j] = r
    return design


def paired_map(mode, energies):
    """Align independent innovations across layouts, preserving the raw law.

    Only the simulation uses the population parameters. An orthogonal change
    of coordinates in the independent Gaussian sources aligns P and A and
    the residual part of B. Its sign is chosen so that the shared part of B
    has the same sign relative to the residual in the three energy estimates.
    """
    design = sources(mode, energies)
    if energies[-1] <= 0.:
        raise ValueError('paired simulation requires positive independent energy')
    contrasts = basis(mode) @ design
    q, r = np.linalg.qr(contrasts.T, mode='complete')
    rotation = q*np.where(np.r_[np.diag(r), np.ones(6)] < 0., -1., 1.)
    if contrasts[1] @ contrasts[2] > 0.:
        rotation[:, 2] *= -1.
    result = design @ rotation
    if not np.allclose(result @ result.T, design @ design.T, rtol=1.e-12, atol=1.e-14):
        raise ArithmeticError('raw measurement covariance changed')
    return result


def estimator_covariance(mode, energies, rows, dimension):
    """Exact covariance of the unclipped (write, read) estimates."""
    if (not isinstance(rows, int) or not isinstance(dimension, int)
            or rows < 1 or dimension < 1):
        raise ValueError('need positive integer row and coordinate counts')
    contrasts = basis(mode) @ sources(mode, energies)
    mix = np.array([[-.25, -.5, .5], [.5, 1., 0.]] if mode == 'U'
                   else [[-.5, -.5, .5], [.625, 1., 0.]])
    return (2./(rows*dimension))*mix @ ((contrasts @ contrasts.T)**2) @ mix.T
