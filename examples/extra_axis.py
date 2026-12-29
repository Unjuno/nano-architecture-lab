"""Two exact paths with the same gates and zero adjacent value cosines."""
import numpy as np

from augmented_row import AugmentedRow
from dual_code import DualRowCode
from trace_read import read


def run(width, writes):
    """Read before clipping. Average the observation error analytically."""
    key = np.ones((1, 1))
    sigma = .25
    state = np.zeros((1, 1, width))
    target = np.eye(width)[0:1]
    base, longer = DualRowCode(state, sigma), AugmentedRow(state, sigma)
    for i, axis in enumerate((0, *writes)):
        value = np.eye(width)[axis:axis+1]
        gates = dict(alpha=1., beta=1. if not i else .5, mark=i == 0)
        base = base.write(key, value, **gates)
        longer = longer.write(key, value, **gates, corr=0.)
    risks = []
    for memory in (base, longer):
        error = read(memory.state, memory.query)-target
        risks.append(np.sum(error**2)+sigma**2*np.sum(memory.query**2))
    return base, longer, risks


if __name__ == '__main__':
    for p, writes in ((2, (1, 0)), (3, (1, 2, 1))):
        base, longer, (k, r) = run(p, writes)
        print(f'p={p}   x_K={base.query.item():.6f}   x_R={longer.query.item():.6f}   '
              f'risk_K={k:.6f}   risk_R={r:.6f}')
