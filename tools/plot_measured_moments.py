"""Measurements at the marked write, jointly and one at a time."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(str(p), b, s) for p in (4, 16, 64, 256) for b in ('0.5', '1.0') for s in ('0.03', '0.30')]


def values(source=None):
    with (source or ROOT/'measured_moments.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def value(p, b, s, mode):
        tag = f'p={p} beta={b} sigma={s}'
        row = rows['primary', f'{tag} OO_minus_{mode}']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        dif = [float(rows[tag+' lag=all', m]['mean']) for m in ('OO', mode)]
        if not lo <= mean <= hi or int(row['seeds']) != 4096:
            raise ValueError('invalid seed count or interval')
        np.testing.assert_allclose(mean, dif[0]-dif[1], rtol=0., atol=1.e-12)
        return mean, lo, hi

    return 1000.*np.array([[value(*cell, mode) for cell in CELLS] for mode in ('XO', 'OX', 'XX')])


def plot(source=None, target=None):
    render(values(source),
           title='指定時の主状態から、指定値との内積と行どうしの内積を両方測る効果',
           subtitle='平均で初期化する OO の二乗誤差から、実測で置き換えた場合の誤差を引いた。正なら改善。横軸の目盛りは列ごとに異なる。',
           headers=('値次元', '率', '雑音'), labels=CELLS,
           panels=[('指定値 q　OO − XO', (-62., 187.), [-50., 0., 50., 100., 150.]),
                   ('行の内積 M と c　OO − OX', (-1210., 105.), [-1000., -500., 0.]),
                   ('両方　OO − XX', (-22., 231.), [0., 50., 100., 150., 200.])],
           annotation='差を1,000倍して表示。q は主状態と指定値の積。M は行どうしの内積、c は主状態とその時点の値の積。',
           caption='実験236　4,096シード、指定後1・8・32・128件の平均と95%同時区間。率は指定後の書き込み率、雑音は観測時の尺度。',
           target=target or ROOT/'docs'/'measured_moments.png', decimals=2, groups=4)


if __name__ == '__main__':
    plot()
