"""Two coordinates suffice to reverse a ranking by changing only the next correlation."""
import numpy as np

from guarded_write import optimal
from key_history import KeyHistory
from key_sketch import KeySketch
from query_moments import Archive, StateMoments
from terminal_cost import TerminalCost


def run(r):
    key, anchor = np.eye(2)[None, 0], np.eye(2)[None, 1]
    history = np.stack([anchor, anchor, anchor, key, key], 1)
    full = KeyHistory.collect(history)
    short = KeySketch.empty(1, 2, 1)
    for k in history.transpose(1, 0, 2):
        short = short.append(k)
    # All old writes were skipped. Old values are uncorrelated with each other.
    state = StateMoments.empty(1, 2)
    archive = Archive(full.outer_sum, state.gram, key, 5)
    cost = TerminalCost.from_history(state, archive, key, anchor, alpha=1., corr=r)
    a, b = optimal(key, anchor, full.cost()), short.direction(key, anchor)
    choices = (a, b, cost.direction())
    terms = np.array(cost.decompose(a, b, full.cost()))[:, 0]
    # All old targets have norm one. Restore the constant omitted in cost.error.
    return np.array([[z[0, 0], 1.+cost.error(z)[0]] for z in choices]), terms


if __name__ == '__main__':
    for corr in (-.9, .9):
        rows, parts = run(corr)
        print(f'r={corr:+.1f}')
        for mode, (first, loss) in zip('ABX', rows, strict=True):
            print(f'{mode}  z1={first:.6f}  J={loss:.6f}')
        print(f'local={parts[0]:+.6f}  tilt={parts[1]:+.6f}  cross={parts[2]:+.6f}')
