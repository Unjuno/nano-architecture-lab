"""An indistinguishable pair of noise levels and the resulting minimax cost."""
import numpy as np

from examples.noise_budget import compare
from signed_probes import contrast, moments, orientations


def pair(seed=252):
    """Each array of differences is identical for every orientation."""
    state, common, a, b = np.random.default_rng(seed).normal(size=(4, 4, 4))
    rows = []
    for k in range(5):
        signs = orientations(4, k)
        # Each coordinate has variance sigma^2/4. In the higher-noise case
        # three quarters of that variance is shared upstream of the sign.
        low = state
        high = state+np.sqrt(.75)*common/2.
        rows.append([contrast(base+a/4., signs[:, None]*(base+b/4.), signs)
                     for base in (low, high)])
    return np.array(rows)


if __name__ == '__main__':
    print('Mean estimated / true noise energy')
    print('shared before   after     0/16     8/16    16/16 flipped')
    for f, h in ((0., 0.), (.75, 0.), (.375, .375), (0., .75)):
        row = [f, h, *(moments(16, 16, k, f, h)[0] for k in (0, 8, 16))]
        print('      ', '   '.join(f'{x:6.3f}' for x in row))
    print('largest contrast discrepancy in a coupled example', abs(np.diff(pair(), axis=1)).max())
    print('two-dimensional model, minimum worst excess loss', compare(.5, 1.)[2, -1])
