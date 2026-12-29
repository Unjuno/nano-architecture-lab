"""Experiment 230. Distinguish timing, interpolation order and adaptation effects."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
LAWS = {'five': ('5段階', '各種'), 'coin75': ('独立', '0.75'), 'below75': ('下回る', '0.75'),
        'above75': ('上回る', '0.75'), 'coin100': ('独立', '1.00'), 'below100': ('下回る', '1.00'),
        'above100': ('上回る', '1.00')}
LEVELS = ('0.03', '0.30')


def values(source=None):
    with (source or ROOT/'blend_energy.csv').open() as stream:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(stream)}

    def effect(label, left):
        row = table['primary', f'{label} {left}_minus_H']
        point, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= point <= hi or int(row['seeds']) != 8192:
            raise ValueError('invalid interval or seed count')
        base = float(table[label, left]['mean'])-float(table[label, 'H']['mean'])
        np.testing.assert_allclose(point, base, rtol=0., atol=1e-14)
        return point, lo, hi

    tags = [f'{law} sigma={s} all' for law in LAWS for s in LEVELS]
    return 1000.*np.array([[effect(tag, left) for tag in tags] for left in 'BGI'])


def plot(source=None, target=None):
    render(values(source),
           title='2つの出力の混合比を別の系列で決めると、片方を選ぶ場合より誤差が下がる',
           subtitle='指定からの件数、書き込み率と雑音に応じて出力を混ぜる H と比較。正なら H が有利。10時点の平均で、列ごとに横軸の縮尺が異なる。',
           headers=('規則', '強い率', '雑音'),
           labels=[(name, high, s) for name, high in LAWS.values() for s in LEVELS],
           panels=[('片方を選ぶ B − H', (-.1, 2.), [0, .5, 1., 1.5, 2.]),
                   ('件数を使わない G − H', (-.08, .33), [0., .1, .2, .3]),
                   ('方向を先に混ぜる I − H', (-.06, 1.12), [0., .25, .5, .75, 1.])],
           annotation='下回る・上回るは、新しい値と予測の内積を条件付き平均と比べ、どちらの場合に強く書くかを表す。5段階のみ訓練と同じ分布。',
           caption='実験230　訓練4,096、評価8,192シード。平均二乗誤差の差を1,000倍した値。横線は固定した表に対する95%同時区間。',
           target=target or ROOT/'docs'/'blend_energy.png', decimals=3, groups=7)


if __name__ == '__main__':
    plot()
