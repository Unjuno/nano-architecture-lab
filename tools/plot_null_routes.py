"""How close to a skipped write is a weak write? Paired post-clipping changes."""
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
    with (source or ROOT/'null_routes.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'r={r} sigma={s} {t} {k}_E_minus_Z'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for r, s, t in CASES] for k in 'UNW'])


def plot(source=None, target=None):
    labels = [(r.replace('-', '−'), s, '前半' if t == 'early' else '後半') for r, s, t in CASES]
    render(values(source), title='見送りを弱い書き込みに替えると、零空間を除くだけの方式で誤差が急増する',
           subtitle='書き込み率の組を (0, 0.90) から (0.01, 0.89) に変更。二乗誤差の増減（1,000倍）と95%同時区間。列ごとに目盛りが異なる。',
           headers=('値内積', '雑音', '期間'), labels=labels, groups=4, decimals=2,
           panels=(('U　補正なし', (-1.5, 3.7), [-1, 0, 1, 2, 3]),
                   ('N　零空間を除く', (-60, 1450), [0, 350, 700, 1050, 1400]),
                   ('W　弱い方向も抑える', (-1.5, 21), [0, 5, 10, 15, 20])),
           annotation='N は信号がわずかでもある方向をすべて残す。W は行どうしの内積の固有値が観測雑音の分散尺度に比べて小さい方向を弱める。',
           caption='値は4次元、4,096シードで出力長を1以下に制限。前半は1・8件後、後半は14・20件後の平均。緑は増加、茶は減少、灰色は未確定。',
           target=target or ROOT/'docs'/'null_routes.png')


if __name__ == '__main__':
    plot()
