"""Compare prefix weighting at fixed rank and two different query mixes."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6'), ('4', '8')))
PANELS = (('matched', 'H'), ('matched', 'T'), ('uniform', 'T'))


def values(source=None):
    with (source or ROOT/'dated_rank.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[1000.*float(rows[f'a={a} r={r} {g} {m}{j}_minus_P{j}'][k])
                       for k in ('mean', 'joint_lower', 'joint_upper')]
                      for a, r, j in CASES] for g, m in PANELS])


def plot(source=None, target=None):
    rows = [(a, r.replace('-', '−'), j) for a, r, j in CASES]
    render(values(source), title='4列や8列に圧縮しても、指定前の重みを増やす効果は問い合わせ先で逆転する',
           subtitle='最新1件の誤差と過去への問い合わせの誤差を足した値の差（1,000倍）と95%同時区間。正なら指定前を6倍に数える P が優位。',
           headers=('キー', '値', '列数'), labels=rows, groups=4, decimals=2,
           panels=(('指定前75%　H − P', (-6, 79), [0, 20, 40, 60]),
                   ('指定前75%　T − P', (-6, 79), [0, 20, 40, 60]),
                   ('指定前33%　T − P', (-79, 6), [-60, -40, -20, 0])),
           annotation='H は指定前だけを集計。T は指定後もすべて同じ重みで追加。P は指定前の各キーの重みが指定後の6倍。同じ列数どうしを比較した。',
           caption='キーと値の欄は隣接内積。4,096シード、128件後に評価。指定前から読む割合は左と中央が378/505、右が63/190。',
           target=target or ROOT/'docs'/'dated_rank.png')


if __name__ == '__main__':
    plot()
