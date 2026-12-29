"""Run python -m examples.vanishing_write for a zero vs weak write."""
import numpy as np

from null_read import MomentRoot, plan


def run(beta, sigma=.1):
    # Row 2 has no energy at the mark. Its cross moment is a prior candidate.
    root = MomentRoot(np.diag([1., 0.]), np.array([1., 0.]))
    k = np.array([0., 1.])
    after = root.advance(k, alpha=1., beta=beta, corr=0.)
    u = np.array([1., 1.-beta])
    return plan(after.factor, u, sigma)


if __name__ == '__main__':
    for beta in (0., .001, .01, .1):
        p = run(beta)
        print(f'書き込み率 {beta:.3f}　階数 {p.rank}　U {p.raw[1]:.6f}　'
              f'N {p.restricted[1]:.6f}　W {p.smooth[1]:.6f}')
