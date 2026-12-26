"""Use a record-wide odd/even contrast to decide when to veto local turns."""
import sys

import numpy as np

from alternating_gate import collect, contributions, masks, read_scales, read_tables, report

SEEDS = range(44900, 45028)


def contrast(code):
    pairs = code.astype(int).reshape(*code.shape[:-1], -1, 2)
    return abs((pairs[..., 0]-pairs[..., 1]).sum(-1))


def detect(code):
    return contrast(code) >= 4


def scores(x, levels):
    code = x[..., 0].astype(int)
    m = levels[code]
    a, b = x[..., 1], x[..., 2]
    eligible, turn, _ = masks(code)
    flag = detect(code)

    def change(mask):
        d = sum(contributions(m, mask))
        return (d*((2*m+d)*a-2*b)).sum(-1)

    base, local = change(eligible), change(turn)
    combined = np.where(flag, local, base)
    stop = np.where(flag, 0., base)
    # Expected loss if flags were assigned to other records by a uniform permutation.
    shuffled = base+flag.mean(-1, keepdims=True)*(local-base)
    return np.stack([flag, base, local, combined, combined-base, combined-local,
                     combined-shuffled, combined-stop], axis=-1).mean(-2)


def run(out, scales, levels):
    fields = ('flag', 'distance', 'turn', 'combined', 'vs_distance', 'vs_turn',
              'vs_shuffled', 'vs_stop')
    report(out, scores(collect(scales, SEEDS), levels), fields)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        run(sys.stdout, read_scales(sys.stdin), read_tables(stream)['shared', 'before'])
