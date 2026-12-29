"""Compare fixed and pooled readout levels after a change in correlation."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
LAWS = {'pulse': '基準', 'edge': '1件変更', 'smooth': '一定'}
CONDITIONS = [(law, b, s) for law in LAWS for b in ('0.5', '1.0') for s in ('0.03', '0.30')]


def values(source=None):
    with (source or ROOT/'pooled_compare.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def effect(law, beta, sigma, left, right):
        tag = f'{law} beta={beta} sigma={sigma}'
        a, b = [float(rows[tag+' lag=all', name]['mean']) for name in (left, right)]
        row = rows['primary', f'{tag} {left}_minus_{right}']
        mean, lo, hi = [float(row[x]) for x in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= mean <= hi or int(row['seeds']) != 1024:
            raise ValueError('invalid simultaneous interval or block count')
        np.testing.assert_allclose(mean, a-b, atol=1e-14, rtol=0.)
        return mean, lo, hi

    return 1000*np.array([[effect(*cell, left, right) for cell in CONDITIONS]
                          for left, right in [('S', 'Q'), ('S', 'B16'), ('Q', 'B16')]])


def plot(source=None, target=None):
    render(values(source),
           title='固定した分母と16系列で測り直した分母の優劣が、相関の条件で入れ替わった',
           subtitle='出力の向きを揃え、長さを決める分母を変えた。数値は平均二乗誤差の差を1,000倍したもの。正なら右側の方式が低誤差。',
           headers=('相関', '書込率', '雑音'),
           labels=[(LAWS[k], b, s) for k, b, s in CONDITIONS],
           panels=[('個別 S − 固定 Q', (-14., 19.), [-10, -5, 0, 5, 10, 15]),
                   ('個別 S − 16系列 B16', (-9., 19.), [-5, 0, 5, 10, 15]),
                   ('固定 Q − 16系列 B16', (-6., 22.), [-5, 0, 5, 10, 15, 20])],
           annotation='基準では指定直後の60件に相関の変化がある。「1件変更」ではその最初の1件の内積を変え、「一定」では60件の変化をすべて除いた。',
           caption='実験219　32,768シード、独立な1,024ブロック。横線は95%同時区間。記号より短い場合がある。灰色は区間がゼロを含む。',
           target=target or ROOT/'docs'/'pooled_compare.png')


if __name__ == '__main__':
    plot()
