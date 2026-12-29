"""Three comparisons at the skip boundary with the even writing rate held at 0.9."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('-0.6', '+0.6'), ('0.03', '0.30'), ('early', 'late')))


def values(source=None):
    with (source or ROOT/'support_limit.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[scale*float(rows[f'r={r} sigma={s} {t} {k}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for r, s, t in CASES]
                     for k, scale in [('jump', 1.), ('tiny_minus_limit_N', 1.e6), ('tiny_minus_limit_W', 1.e6)]])


def plot(source=None, target=None):
    labels = [(r.replace('-', '−'), s, '前半' if t == 'early' else '後半') for r, s, t in CASES]
    render(values(source), title='弱く書き込んだときの誤差は、見送ったときよりも右極限に近い',
           subtitle='奇数回の書き込み率を変更。偶数回は0.90で固定。出力長を1以下に制限した後の二乗誤差の差と95%同時区間。',
           headers=('値内積', '雑音', '期間'), labels=labels, groups=4, decimals=3,
           panels=(('N　右極限 − 見送り', (-.08, 1.43), [0, .35, .7, 1.05, 1.4]),
                   ('N　微小 − 右極限（百万倍）', (-2.1, 4.4), [-2, 0, 2, 4]),
                   ('W　微小 − 見送り（百万倍）', (-2.1, 4.4), [-2, 0, 2, 4])),
           annotation='微小は書き込み率0.00001。N は信号のない方向だけを除き、W は信号の弱い方向も抑える。左列は原尺度、中央と右列は百万倍。',
           caption='値4次元、4,096シード。前半は1・8件後、後半は14・20件後の平均。緑は増加、灰色は符号が未確定。',
           target=target or ROOT/'docs'/'support_limit.png')


if __name__ == '__main__':
    plot()
