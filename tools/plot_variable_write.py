"""Compare current-gate projection with fixed directions and trace replacement."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
TRAJECTORIES = {'binary': '2段階', 'five': '5段階', 'alternate': '交互'}
WINDOWS = {'dense': ('連続', '8'), 'sparse': ('4時点', '4'),
           'middle': ('中期', '6'), 'late': ('後期', '3')}


def values(source=None):
    with (source or ROOT/'variable_write.csv').open() as stream:
        data = {(r['scope'], r['metric']): r for r in csv.DictReader(stream)}

    def effect(law, window, left):
        prefix = law+' '+window
        row = data['primary', prefix+' '+left+'_minus_C']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= mean <= hi or int(row['seeds']) != 8192:
            raise ValueError('unexpected interval or sample size')
        diff = float(data[prefix, left]['mean'])-float(data[prefix, 'C']['mean'])
        np.testing.assert_allclose(mean, diff, atol=1e-14, rtol=0.)
        return mean, lo, hi

    return 1000*np.array([[effect(law, w, name) for law in TRAJECTORIES for w in WINDOWS]
                          for name in 'TPD'])


def plot(source=None, target=None):
    render(values(source),
           title='書き込み率に応じて読み方を選び、更新に渡す方向は元のままにする',
           subtitle='現在の書き込み率が0.75以上のときだけ、最新キーに直交させて読む方式 C と比べた。正なら C の平均二乗誤差が低い。',
           headers=('率の変化', '期間', '点数'),
           labels=[(x, *y) for x in TRAJECTORIES.values() for y in WINDOWS.values()],
           panels=[('直交化なし T − C', (-1., 17.), [0, 4, 8, 12, 16]),
                   ('常に直交化 P − C', (-.17, 2.35), [0, .5, 1, 1.5, 2]),
                   ('更新にも反映 D − C', (-.4, 6.6), [0, 2, 4, 6])],
           annotation='指定後の観測時点は、連続が1〜8件後、4時点が1、8、32、128件後、中期が2〜7件後、後期が8、32、128件後。',
           caption='実験224　8,192シード。数値は平均二乗誤差の差を1,000倍したもの。横線は95%同時区間。灰色は区間がゼロを含む。',
           target=target or ROOT/'docs'/'variable_write.png', decimals=3)


if __name__ == '__main__':
    plot()
