"""Plot the change from four to eight columns with and without trace compensation."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('16', '256'), ('0.5', '1.0'), ('0.03', '0.30')))
FIELDS = ('loss_T4_minus_T8', 'loss_A4_minus_A8', 'loss_keep80')


def values(source=None):
    with (source or ROOT/'residual_rank.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'p={p} beta={b} sigma={s} {k}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for p, b, s in CASES] for k in FIELDS])


def plot(source=None, target=None):
    render(values(source), title='捨てた成分を均等に補うと、4列から8列への拡張が全条件で効く',
           subtitle='出力の長さを1以下にした後の二乗誤差の差（1,000倍）と95%同時区間。左と中央は正なら8列のほうが低誤差。',
           headers=('値次元', '書込率', '雑音'), labels=CASES, groups=2, decimals=2,
           panels=(('補正なし　T4 − T8', (-38, 69), [-30, 0, 30, 60]),
                   ('均等に補正　A4 − A8', (-2, 38), [0, 10, 20, 30]),
                   ('改善幅の80%を超えたか', (-54, 14), [-50, -25, 0, 10])),
           annotation='右は 0.2 O + 0.8 X − A8。正なら、指定時に両方の内積を測った X が、平均で始める O から改善した幅の80%を A8 が超える。',
           caption='各点は4,096シード、2組の値、指定後1・8・32・128件の平均。緑は正、茶は負、灰色は区間がゼロを含む。列ごとに目盛りが異なる。',
           target=target or ROOT/'docs'/'residual_rank.png')


if __name__ == '__main__':
    plot()
