"""Run python -m examples.moment_query. Read with no supplied cosine schedule."""
import numpy as np

from conditional_mark import MomentMemory
from lab import unit
from marked_product import ProductTrace


def run():
    rng = np.random.default_rng(613)
    memory = MomentMemory(ProductTrace(np.zeros((1, 4, 48))))
    for t in range(12):
        key, value = [unit(rng.standard_normal((1, width))) for width in (4, 48)]
        mark = t == 6
        if mark:
            target = value
        memory = memory.write(key, value, alpha=.995, beta=1. if mark else .5, mark=mark)
    code = memory.coefficient(.03)
    # The code can be chosen before the observation matrix is available.
    observed = memory.trace.state+.03*rng.normal(size=memory.trace.state.shape)/np.sqrt(48)
    output = memory.read(observed, sigma=.03)
    return memory, code, observed, output, np.sum((output-target)**2)


if __name__ == '__main__':
    _, code, _, output, loss = run()
    print(f'読み出し係数 {code[0].round(5)}')
    print(f'出力の長さ {np.linalg.norm(output):.5f}　指定値の二乗誤差 {loss:.5f}')
