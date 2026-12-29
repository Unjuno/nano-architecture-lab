"""Effect of deciding a regularized read coefficient before observation noise arrives."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(str(p), b, s) for p in (15, 16, 17, 64)
         for b in ('0.5', '1.0') for s in ('0.03', '0.30')]


def values(source=None):
    with (source or ROOT/'dual_read.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def value(p, b, s, mode):
        tag = f'p={p} beta={b} sigma={s}'
        row = rows['primary', f'{tag} {mode}_minus_K']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        left, right = [float(rows[tag+' lag=all', k]['mean']) for k in (mode, 'K')]
        if not lo <= mean <= hi or int(row['seeds']) != 4096:
            raise ValueError('invalid seed count or interval')
        np.testing.assert_allclose(mean, left-right, rtol=0., atol=1.e-12)
        return mean, lo, hi

    return 1000.*np.array([[value(*cell, mode) for cell in CELLS] for mode in 'NUW'])


def plot(source=None, target=None):
    render(values(source),
           title='書き込み時に係数を決めると、同じ正則化でも読み出し誤差が下がる',
           subtitle='各方式から、正しい雑音の尺度で書き込み時に係数を決めた K の誤差を引いた。左は計算する時点、中央と右は想定する雑音だけを変えた。',
           headers=('値次元', '率', '雑音'), labels=CELLS,
           panels=[('観測後に計算　N − K', (-3., 71.), [0., 20., 40., 60.]),
                   ('雑音を半分と想定　U − K', (-4., 89.), [0., 20., 40., 60., 80.]),
                   ('雑音を2倍と想定　W − K', (-6., 140.), [0., 40., 80., 120.])],
           annotation='二乗誤差の差を1,000倍。すべての点と95%同時区間がゼロより大きく、正しい尺度で計算した K のほうが低誤差だった。',
           caption='実験228　4,096シード、4時点の平均。キー16次元。雑音は最終的に読み出す行列だけに加えた。',
           target=target or ROOT/'docs'/'dual_read.png', decimals=2, groups=4)


if __name__ == '__main__':
    plot()
