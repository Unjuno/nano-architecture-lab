"""Measure the extra benefit of searching for two rounding changes."""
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
FIELDS = ('D_minus_G', 'D_minus_T', 'G_minus_T')


def values(source=None):
    with (source or ROOT/'pair_rounding.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'beta={b} sigma={s} {kind}_{name}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for b, s, kind in CASES] for name in FIELDS])


def plot(source=None, target=None):
    labels = [(b, s, '出力' if kind == 'loss' else '復元') for b, s, kind in CASES]
    render(values(source), title='丸め方を2成分まで選び直すと、1成分の場合からどれだけ改善するか',
           subtitle='平均差を1,000倍で表示。正なら右の方式が低誤差。線は95%同時区間。右端の列は横軸の目盛りを拡大した。',
           headers=('書込率', '雑音', '指標'), labels=labels, groups=4, decimals=3,
           panels=(('D − G　最初の変更を残す', (-.6, 5.8), [0, 1, 2, 3, 4, 5]),
                   ('D − T　すべての組を試す', (-.6, 5.8), [0, 1, 2, 3, 4, 5]),
                   ('G − T　2方式の差', (-.36, 1.4), [0, .4, .8, 1.2])),
           annotation='D は1成分までの17候補、G は最初の変更を含む組も試す最大32候補、T は2成分までの137候補。すべて16ビットで保存する。',
           caption='出力は指定値との二乗誤差、復元は各書き込みで受け取る値と指定時の値との二乗距離。灰色は差の符号が未確定。4,096シード。',
           target=target or ROOT/'docs'/'pair_rounding.png')


if __name__ == '__main__':
    plot()
