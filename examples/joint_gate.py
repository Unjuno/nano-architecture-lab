"""A zero prior, one protected key and a single nonmonotone write response."""
import numpy as np

from gate_profile import Profile
from query_moments import Archive, StateMoments


def run(noise):
    k, m = np.eye(2)
    state = StateMoments.empty(2)
    history = Archive(np.diag([1., 15.]), np.zeros((2, 2)), k, 16)
    cost = Profile.create(state, history, k, m, alpha=1., corr=0.)
    gate, constrained, bounded = cost.optima(noise)
    z = cost.direction(gate)
    free = cost.latest(z, gate, noise)+cost.old_excess(z)
    limit = cost.latest(bounded, constrained, noise)+cost.old_excess(bounded)
    return gate, z[..., 0], free, constrained, bounded[..., 0], limit


if __name__ == '__main__':
    sigma = np.array([0., .3, 1., 2., 3., 4., 5.])
    print('sigma  gate    response cost    gate_C   response_C  cost_C')
    for row in zip(sigma, *run(sigma), strict=True):
        print(' '.join(f'{x:.6f}' for x in row))
