"""Noise, regularization and auxiliary-state effects in a moving row space."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (8, 15, 16, 17, 24, 64)
WRITES = ('0.5', '1.0')
CELLS = [(str(p), b) for p in WIDTHS for b in WRITES]


def values(source=None):
    with (source or ROOT/'row_transport.csv').open() as handle:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def measure(label, pair):
        row = table['primary', label+' '+pair]
        y, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= y <= hi or int(row['seeds']) != 4096:
            raise ValueError('invalid interval or number of test sequences')
        a, b = [float(table[label+' lag=all', key]['mean']) for key in pair.split('_minus_')]
        np.testing.assert_allclose(y, a-b, atol=1.e-13, rtol=0.)
        return y, lo, hi

    tags = [f'p={p} beta={b}' for p, b in CELLS]
    return np.array([[measure(label, pair) for label in tags]
                     for pair in ('P_minus_P0', 'P_minus_D', 'Z_minus_D')])


def plot(source=None, target=None):
    render(values(source),
           title='値もキーも16次元のとき、読み出し時の雑音による悪化が特に大きい',
           subtitle='各列は二乗誤差の差。左は主状態に雑音を加えた影響。中央は正則化の効果。右は正則化を揃えて補助ベクトルだけ変えた効果。',
           headers=('値次元', 'キー', '率'), labels=[(p, '16', b) for p, b in CELLS],
           panels=[('雑音の影響 P − P₀', (-.025, .68), [0., .2, .4, .6]),
                   ('正則化 P − D', (-.37, .39), [-.3, -.15, 0., .15, .3]),
                   ('補助記憶 Z − D', (-.025, .45), [0., .1, .2, .3, .4])],
           annotation='中央と右が正なら D が低誤差。16次元以下では無雑音の場合に復元できたが、指定値を直接保存する以上の数の補助要素が必要。',
           caption='実験217　4,096シード。指定後1、8、32、128件の平均。横線は95%同時区間。観測雑音の尺度は0.03。',
           target=target or ROOT/'docs'/'row_transport.png', decimals=3, groups=6)


if __name__ == '__main__':
    plot()
