"""History and current-choice contributions to the effect of the write policy."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
HIGH = ('0.75', '1.00')
LEVELS = ('0.03', '0.30')
WINDOWS = {'dense': '連続', 'sparse': '4時点'}
PARTS = ('below_minus_above', 'current', 'past')


def values(source=None):
    with (source or ROOT/'conditional_write.csv').open() as handle:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def measure(tag, field):
        row = table['primary', tag+' '+field]
        v, a, b = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not a <= v <= b or int(row['seeds']) != 8192:
            raise ValueError('inconsistent experiment size or interval')
        np.testing.assert_allclose(float(table[tag, field]['mean']), v, rtol=0., atol=1.e-14)
        return v, a, b

    tags = [f'high={h} sigma={s} {w}' for h in HIGH for s in LEVELS for w in WINDOWS]
    triples = 1000*np.array([[measure(tag, field) for tag in tags] for field in PARTS])
    np.testing.assert_allclose(triples[0, :, 0], triples[1:, :, 0].sum(0), atol=1e-11, rtol=0.)
    return triples


def plot(source=None, target=None):
    area, ticks = (-5.8, 1.8), [-5, -4, -3, -2, -1, 0, 1]
    render(values(source),
           title='強く書く確率が同じでも、予測から外れた値を強く書くと平均誤差が下がる',
           subtitle='予測と新しい値の内積が条件付き平均を下回るときに強く書く場合から、上回るときに強く書く場合を引いた。負なら前者が有利。',
           headers=('強い率', '雑音', '期間'),
           labels=[(h, s, w) for h in HIGH for s in LEVELS for w in WINDOWS.values()],
           panels=[(label, area, ticks) for label in ('全体の差', '今回の選択による差', '過去の書き込みによる差')],
           annotation='連続は指定後1〜8件、4時点は1、8、32、128件後の平均。右2列の平均値を足すと左列に一致する。区間の端点は足し合わせられない。',
           caption='実験229　8,192シード。平均二乗誤差の差を1,000倍した値。横線は95%同時区間。灰色はゼロを含む区間。',
           target=target or ROOT/'docs'/'conditional_write.png', decimals=3, groups=2)


if __name__ == '__main__':
    plot()
