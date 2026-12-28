"""Identical final states, opposite targets. Only the two side vectors differ."""
import numpy as np

from row_code import RowCode
from trace_read import WriteDirection


def run(rank_drop=False):
    x, y = [np.tile(row, (2, 1)) for row in np.eye(2)]
    targets = x.copy()
    targets[1] *= -1.
    first = y if rank_drop else .5*x+np.sqrt(.75)*y
    memory = RowCode(np.zeros((2, 2, 2)))
    coefficient = WriteDirection()
    for t, (key, value) in enumerate(((y, y), (x, targets), (x, first), (y, -np.sqrt(.75)*x+.5*y))):
        controls = dict(alpha=1., beta=1., mark=t == 1)
        memory, _, _, _ = memory.write(key, value, **controls)
        coefficient.push(key, **controls)
    return targets, memory, coefficient.direction


if __name__ == '__main__':
    for rank_drop in (False, True):
        target, final, coefficient = run(rank_drop)
        swapped = final._replace(code=final.code[::-1])
        print('途中でランクが落ちる場合' if rank_drop else '全時点で列フルランクの場合（指定以降）')
        print('最終状態は同一', np.array_equal(final.state[0], final.state[1]))
        print('指定した書き込みの係数', coefficient[0])
        print('指定値\n', target)
        print('補助ベクトル\n', final.code.round(4))
        print('復号\n', final.decode().round(4))
        print('補助ベクトルを交換して復号\n', swapped.decode().round(4))
