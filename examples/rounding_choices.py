"""Run python -m examples.rounding_choices for competing local rounding choices."""
import numpy as np

from aware_round import costs
from half_query import prepare
from row_code import decompose


def run(small):
    s = np.array([[.8, -.6*small], [.6, .8*small]])
    factor = decompose(s)
    x = prepare(factor, np.array([.8, .6]), .3)
    return x, costs(factor, x, .3)


if __name__ == '__main__':
    for small in (.01, .001):
        _, result = run(small)
        for i, (d, r) in enumerate(zip(result.decode, result.risk, strict=True)):
            print(f'最小特異値 {small:.3f}　候補 {i}　復元距離 {np.sqrt(d):.6f}　'
                  f'期待誤差の増加分 × 10⁹　{r*1.e9:.4f}')
