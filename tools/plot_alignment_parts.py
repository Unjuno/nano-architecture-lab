"""Cross direction and length when changing the estimated adjacent-value correlation."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(b, p, read) for b in ('0.5', '1.0') for p in ('4', '16', '64', '256') for read in 'EZ']


def values(source=None):
    with (source or ROOT/'alignment_parts.csv').open() as stream:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(stream)}

    def item(name, field):
        row = table['primary', name+' '+field]
        point, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= point <= hi or int(row['seeds']) != 8192:
            raise ValueError('invalid interval or seed count')
        r, d, l, k = [float(table[name+' lag=all', key]['mean']) for key in 'RDLK']
        expected = {'R_minus_K': r-k, 'angle': (r-d+l-k)/2., 'size': (r-l+d-k)/2.}
        np.testing.assert_allclose(point, expected[field], rtol=0., atol=1.e-13)
        return point, lo, hi

    tags = [f'beta={b} p={p} {read}' for b, p, read in CELLS]
    return 1000.*np.array([[item(tag, f) for tag in tags] for f in ('R_minus_K', 'angle', 'size')])


def plot(source=None, target=None):
    data = values(source)
    render(data, title='隣り合う値の内積を補正すると、読み出しの向きと長さにどの効果が出るか',
           subtitle='正なら補正によって二乗誤差が減る。E は補助方向で読み、Z は観測した状態の行同士の内積を使って方向も変える。',
           headers=('率', '値次元', '方式'), labels=CELLS, groups=2,
           panels=[('合計 R − K', (-2.1, 7.8), [-2, 0, 2, 4, 6]),
                   ('向きの寄与 A', (-2.1, 7.8), [-2, 0, 2, 4, 6]),
                   ('長さの寄与 B', (-1.52, 2.92), [-1, 0, 1, 2])],
           annotation='同じ観測で向きと長さを交換し、両方の変更順で平均した寄与を示す。合計は A ＋ B。長さの列のみ横軸の縮尺が異なる。',
           caption='実験222　8,192シード。指定から1、8、32、128件後の平均。差を1,000倍して表示。横線は95%同時区間。灰色は符号が未確定。',
           target=target or ROOT/'docs'/'alignment_parts.png', decimals=3)


if __name__ == '__main__':
    plot()
