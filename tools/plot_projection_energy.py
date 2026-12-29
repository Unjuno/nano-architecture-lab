"""Direction-and-size policy for the three varying write schedules."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
LAWS = {'binary': '2段階', 'five': '5段階', 'alternate': '交互'}
WINDOWS = {'dense': '連続', 'sparse': '4時点'}
LEVELS = ('0.03', '0.30')


def values(source=None):
    with (source or ROOT/'projection_energy.csv').open() as handle:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def measure(label, left):
        row = table['primary', f'{label} {left}_minus_B']
        v, a, b = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not a <= v <= b or int(row['seeds']) != 8192:
            raise ValueError('inconsistent experiment size or interval')
        gap = float(table[label, left]['mean'])-float(table[label, 'B']['mean'])
        np.testing.assert_allclose(gap, v, rtol=0., atol=1.e-14)
        return v, a, b

    labels = [f'{law} sigma={s} {w}' for law in LAWS for s in LEVELS for w in WINDOWS]
    return 1000*np.array([[measure(name, left) for name in labels] for left in 'CTP'])


def plot(source=None, target=None):
    render(values(source),
           title='強い書き込みで最新キーに直交させ、出力の長さもその方向から推定する',
           subtitle='書き込み率0.75以上で直交させる方式 B と比較。正なら B の誤差が小さい。左の比較では長さだけを変えた。',
           headers=('率の変化', '雑音', '期間'),
           labels=[(law, s, period) for law in LAWS.values() for s in LEVELS for period in WINDOWS.values()],
           panels=[('通常の長さ C − B', (-3., 48.), [0, 10, 20, 30, 40]),
                   ('直交化なし T − B', (-1., 18.), [0, 4, 8, 12, 16]),
                   ('常に直交化 P − B', (-.4, 5.2), [0, 1, 2, 3, 4, 5])],
           annotation='連続は指定後1〜8件、4時点は1、8、32、128件後を等しく平均。5段階、雑音0.03、連続の P − B は符号が未確定。',
           caption='実験226　8,192シード。平均二乗誤差の差を1,000倍した値。横線は95%同時区間。灰色はゼロを含む区間。',
           target=target or ROOT/'docs'/'projection_energy.png', decimals=3)


if __name__ == '__main__':
    plot()
