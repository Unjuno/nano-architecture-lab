"""How much a known or estimated adjacent cosine changes the final read."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render


ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('24', '64', '256'), ('0.5', '0.9'), ('0.03', '0.30')))
FIELDS = ('K_minus_R', 'K_minus_E', 'E_minus_R')


def values(source=None):
    with (source or ROOT/'augmented_read.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'p={p} beta={b} sigma={s} loss_{m}'][key])
                       for key in ('mean', 'joint_lower', 'joint_upper')]
                      for p, b, s in CASES] for m in FIELDS])


def plot(source=None, target=None):
    scales = ((-.65, 8.35), [0, 2, 4, 6, 8])
    render(values(source), title='行空間に1方向を加える効果は、隣り合う値の内積を推定しても残るか',
           subtitle='出力の長さを1以下にした後の平均二乗誤差の差を1,000倍で表示。正なら右の方式が低誤差。線は95%同時区間。',
           headers=('次元', '書込率', '雑音'), labels=CASES, groups=3, decimals=3,
           panels=tuple((name, *scales) for name in
                        ('K − R　真の内積を使う', 'K − E　内積を推定する', 'E − R　推定で失う分')),
           annotation='K は主状態の行空間だけを使う。R と E は直前の値のうち行空間に含まれない方向も使う。この12条件では全列で差が正。',
           caption='各4,096シード、指定後1・8・32・128件を等しく平均。行空間に1方向を加えると全空間になる17次元は別に表で示した。',
           target=target or ROOT/'docs'/'augmented_read.png')


if __name__ == '__main__':
    plot()
