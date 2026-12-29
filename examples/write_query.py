"""Run python -m examples.write_query. Perform a noisy read with no new solve."""
import numpy as np

from dual_code import DualRowCode, recall, recover
from lab import unit


def run(sigma=.03):
    # Deliberately make the value wider than the auxiliary query.
    rng = np.random.default_rng(228)
    memory = DualRowCode(np.zeros((1, 4, 12)), sigma)
    for t in range(16):
        key = unit(rng.normal(size=(1, 4)))
        value = unit(rng.normal(size=(1, 12)))
        memory = memory.write(key, value, alpha=.995, beta=1. if t == 7 else .5, mark=t == 7)
    observed = memory.state+sigma*rng.normal(size=memory.state.shape)/np.sqrt(12.)
    # At read time only the observed matrix and the stored query are required.
    output = recall(observed, memory.query).output
    # At the next write the clean state makes the change of coordinates reversible.
    code = recover(memory.state, memory.query, sigma)
    return memory, observed, output, code


if __name__ == '__main__':
    record, observation, prediction, q = run()
    print(f'保存した係数 {record.query.size}個　出力 {prediction.size}次元')
    print(f'出力の長さ {np.linalg.norm(prediction):.6f}　復元した補助ベクトルの長さ {np.linalg.norm(q):.6f}')
