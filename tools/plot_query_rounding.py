"""Benefit of choosing one adjacent binary16 component over rounding to nearest."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.5', '1.0'), ('0.03', '0.30'), ('loss', 'drift')))


def values(source=None):
    with (source or ROOT/'query_rounding.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'beta={b} sigma={s} {m}_B_minus_{c}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for b, s, m in CASES] for c in 'DRP'])


def plot(source=None, target=None):
    labels = [(b, s, '出力' if m == 'loss' else '復元') for b, s, m in CASES]
    render(values(source), title='次の復元誤差を小さくする丸め方が、指定した値の読み出しも改善した',
           subtitle='最近接で丸めた場合から各方式の誤差を引いた差（1,000倍）と95%同時区間。正なら改善。列ごとに目盛りが異なる。',
           headers=('書込率', '雑音', '指標'), labels=labels, groups=4, decimals=3,
           panels=(('D　次の復元を優先', (-3, 27), [0, 8, 16, 24]),
                   ('R　現在の読み出しを優先', (-7.3, 1.1), [-6, -4, -2, 0]),
                   ('P　両方の条件を満たす', (-1.5, 12.3), [0, 3, 6, 9, 12])),
           annotation='出力は指定した値との二乗誤差。復元は更新に渡された値と指定時の値との二乗距離。各方式は16成分中1個まで丸める向きを変更する。',
           caption='主状態と係数は毎回16ビットで保存。4,096シード、1・8・32・128件後の平均。緑は改善、茶は悪化、灰色は符号が未確定。',
           target=target or ROOT/'docs'/'query_rounding.png')


if __name__ == '__main__':
    plot()
