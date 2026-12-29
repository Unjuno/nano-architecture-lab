"""Where in the sequence does a refined cosine estimate help?"""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(m, str(p), '0.5') for m in 'EZ' for p in (4, 16, 64, 256)]
PAIRS = (('LL', 'GL'), ('LL', 'LG'), ('GG', 'XG'))


def values(source=None):
    with (source or ROOT/'probe_phases.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def value(mode, p, rate, left, right):
        tag = f'beta={rate} p={p}'
        row = rows['primary', f'{tag} {mode}_{left}_minus_{right}']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        dif = [float(rows[tag+' lag=all', mode+'_'+m]['mean']) for m in (left, right)]
        if not lo <= mean <= hi or int(row['seeds']) != 4096:
            raise ValueError('invalid seed count or interval')
        np.testing.assert_allclose(mean, dif[0]-dif[1], rtol=0., atol=1.e-12)
        return mean, lo, hi

    return 1000.*np.array([[value(*cell, *pair) for cell in CELLS] for pair in PAIRS])


def plot(source=None, target=None):
    render(values(source),
           title='残差を使った内積推定は、指定時までと指定後で効果が逆になる',
           subtitle='左と中央は残差を使う時期だけを変更。右は残差を使い続ける方式の補助方向を、指定時に主状態と指定値の積で置き換えた。',
           headers=('出力', '値次元', '率'), labels=CELLS,
           panels=[('指定時まで　LL − GL', (-9.4, .65), [-8., -6., -4., -2., 0.]),
                   ('指定後　LL − LG', (-.65, 8.6), [0., 2., 4., 6., 8.]),
                   ('指定時の実測　GG − XG', (-18., 274.), [0., 80., 160., 240.])],
           annotation='二乗誤差の差を1,000倍。正なら変更で改善。E は長さを調整し、Z は観測行列から読み出す方向も変える。',
           caption='実験235　4,096シードの平均と95%同時区間。キー16次元、指定後の書き込み率0.5、観測雑音の尺度0.03。',
           target=target or ROOT/'docs'/'probe_phases.png', decimals=2, groups=2)


if __name__ == '__main__':
    plot()
