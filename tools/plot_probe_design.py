"""The four-read bound and the effect of changing only the persistence of offsets."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6'), ('0.50', '1.00')))
FIELDS = ('pair_M_minus_U', 'H B_minus_U', 'P B_minus_U')


def values(source=None):
    with (source or ROOT/'probe_design.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'a={a} r={r} sigma={s} {key}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for a, r, s in CASES] for key in FIELDS])


def plot(source=None, target=None):
    labels = [(a, r.replace('-', '−'), s) for a, r, s in CASES]
    render(values(source), title='交互に向きを変える場合と、最後の1回だけを反転する場合',
           subtitle='平均差と95%同時区間を1,000倍で表示。正なら最後の1回だけを反転する U が低誤差。列ごとに横軸の尺度が異なる。',
           headers=('キー', '値', '雑音 σ'), labels=labels, groups=4, decimals=3,
           panels=(('M − U　2条件の平均', (-.55, 8.55), [0, 2, 4, 6, 8]),
                   ('B − U　2回共通あり', (-3., 54.), [0, 10, 20, 30, 40, 50]),
                   ('B − U　4回共通のみ', (-1.09, .10), [-1., -.75, -.50, -.25, 0.])),
           annotation='M は交互の符号（B）で信号を消すと区別できない L と H の平均誤差の下限。中央と右は本番をそろえ、校正時の共有範囲だけを変えた。',
           caption='左のキーと値は指定後の隣接内積。校正で同じ未知の値を2回書き、各2回読んだ計512成分から、両方の雑音分散を推定。4,096シード。',
           target=target or ROOT/'docs'/'probe_design.png')


if __name__ == '__main__':
    plot()
