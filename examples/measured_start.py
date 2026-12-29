"""Run python -m examples.measured_start. Use the current S v when a single value is marked."""
import numpy as np

from lab import unit
from marked_product import ProductTrace


def run():
    rng = np.random.default_rng(235)
    keys = unit(rng.normal(size=(12, 4)))
    values = unit(rng.normal(size=(12, 32)))
    memory = ProductTrace(np.zeros((1, 4, 32)))
    rows = []
    for t, (k, v) in enumerate(zip(keys, values, strict=True)):
        memory = memory.write(k[None], v[None], alpha=.995, beta=1. if t == 7 else .5,
                              mark=t == 7, refine=True)
        if t > 7:
            # The target below is used for reporting, never passed back to memory.
            loss = [np.sum((memory.read(mode=m)[0]-values[7])**2) for m in ('E', 'Z')]
            rows.append((t-7, *loss))
    return memory, rows


if __name__ == '__main__':
    final, scores = run()
    print('主状態の形', final.state.shape[1:])
    print('補助要素数', sum(x.size for x in final[1:]))
    for lag, e, z in scores:
        print(f'{lag}件後　E {e:.6f}　Z {z:.6f}')
