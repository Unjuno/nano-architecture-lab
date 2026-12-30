"""Compare whole paths and one-step propagation when only a magnitude is known."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render


ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('24', '64', '256'), ('low', 'high', 'fall')))
FIELDS = ('loss_K_minus_B', 'loss_E_minus_B', 'local_E_minus_B')


def values(source=None):
    with (source or ROOT/'sign_recall.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'p={p} {regime} {name}'][k])
                       for k in ('mean', 'joint_lower', 'joint_upper')]
                      for p, regime in CASES] for name in FIELDS])


def plot(source=None, target=None):
    levels = {'low': ('0.15', '0.15'), 'high': ('0.60', '0.60'), 'fall': ('0.60', '0.15')}
    labels = [(p, *levels[regime]) for p, regime in CASES]
    render(values(source), title='最初の内積の大きさを使うと、後の読み出しと1段の推定はどう変わるか',
           subtitle='平均差と95%同時区間を1,000倍で表示。正なら確率平均 B が低誤差。各列で横軸の目盛りは異なる。',
           headers=('次元', '最初', '後半'), labels=labels, groups=3, decimals=3,
           panels=(('出力　K − B', (-.75, 11.75), [0, 3, 6, 9]),
                   ('出力　E − B', (-2.25, 8.45), [-2, 0, 2, 4, 6, 8]),
                   ('1段　E − B', (-.26, .665), [-.2, 0, .2, .4, .6])),
           annotation='最初と後半は指定後1〜8件と9〜128件の隣接内積の絶対値。K は行空間だけを使う。E は直前の値の射影から推定する。',
           caption='出力は32、128件後の二乗誤差。1段は補正前の成分を揃えた推定誤差。17次元は別表で扱う。4,096シード。灰色は符号が未確定。',
           target=target or ROOT/'docs'/'sign_recall.png')


if __name__ == '__main__':
    plot()
