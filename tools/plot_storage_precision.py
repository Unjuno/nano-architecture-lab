"""Display the cost of storing each query in binary16 at every recurrent step."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('15', '16', '17'), ('0.5', '1.0'), ('0.03', '0.30')))
FIELDS = ('D_minus_B', 'X_minus_J', 'B_minus_C')


def values(source=None):
    with (source or ROOT/'storage_precision.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'p={p} beta={b} sigma={s} {k}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for p, b, s in CASES] for k in FIELDS])


def plot(source=None, target=None):
    render(values(source), title='16ビットで係数を保存しても、雑音が入る前に決める利点は残る',
           subtitle='指定した値への二乗誤差の差（1,000倍）と95%同時区間。正なら右側の方式のほうが低誤差。中央列のみ主状態を倍精度で保存した。',
           headers=('値次元', '書込率', '雑音'), labels=CASES, decimals=3,
           panels=(('D 観測後 − B 書込時', (-3, 100), [0, 25, 50, 75, 100]),
                   ('X 毎回丸める − J 最後だけ', (-.4, 9.6), [0, 3, 6, 9]),
                   ('B 通常 − C 復元倍率を制限', (-24, 1), [-24, -16, -8, 0])),
           annotation='中央の比較では、主状態が正方行列になる16次元で、係数を毎回丸める影響が大きい。右では、復元倍率を制限すると10条件で悪化した。',
           caption='各点は4,096シード、2組の値、指定から1・8・32・128件後の平均。緑は正、茶は負、灰色は区間がゼロを含む。列ごとに目盛りが異なる。',
           target=target or ROOT/'docs'/'storage_precision.png')


if __name__ == '__main__':
    plot()
