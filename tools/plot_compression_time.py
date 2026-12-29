"""Where the observed change in retrieval error comes from over 128 writes."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6'), ('matched', 'uniform')))
FIELDS = ('first', 'middle', 'last')


def values(source=None):
    with (source or ROOT/'compression_time.csv').open() as f:
        data = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(data[f'a={a} r={r} {query} {phase}'][k])
                       for k in ('mean', 'joint_lower', 'joint_upper')]
                      for a, r, query in CASES] for phase in FIELDS])


def plot(source=None, target=None):
    labels = [(a, r.replace('-', '−'), '75%' if q == 'matched' else '33%') for a, r, q in CASES]
    limits = (-8.6, 8.6)
    render(values(source), title='全行列から8列に替えると、どの時期の書き込みが最終誤差を変えるか',
           subtitle='3区間を切り替える全6通りの順序で、各区間を替えたときの平均差を計算。負なら8列に替えたことで誤差が減った。',
           headers=('キー', '値', '指定前'), labels=labels, groups=4, decimals=2,
           panels=tuple((name, limits, [-8, -4, 0, 4, 8]) for name in
                        ('最初の64件', '中間の63件', '最後の1件')),
           annotation='左から3つの平均差の和が、全128件を8列に替えた効果。1,000倍で表示。線は95%同時区間。キーと値はそれぞれの隣接内積。',
           caption='指定前は過去の問い合わせのうち、指定前の63件を読む割合。4,096シード。どの区間でも指定前のキーは6倍に数えて書き込んだ。',
           target=target or ROOT/'docs'/'compression_time.png')


if __name__ == '__main__':
    plot()
