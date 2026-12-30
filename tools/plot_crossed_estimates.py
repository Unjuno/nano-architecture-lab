"""Contrast the fourth sign before and after exchanging output-side estimates."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6'), ('0.50', '1.00')))
FIELDS = ('C_adjusted', 'X_adjusted', 'I_adjusted')


def values(source=None):
    with (source or ROOT/'crossed_estimates.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}

    def interval(field, case):
        a, r, s = case
        rec = rows[f'a={a} r={r} sigma={s} {field}']
        return [1.e6*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]

    return np.array([[interval(field, case) for case in CASES] for field in FIELDS])


def plot(source=None, target=None):
    labels = [(a, r.replace('-', '−'), s) for a, r, s in CASES]
    render(values(source),
           title='出力側の推定値を交換すると、4回目を逆向きに読む利点は残るか',
           subtitle='逆向き D の損失から正向き F の損失を引いた差。調整後の平均と95%同時区間（×10⁻⁶）。左と中央の負の値は D が有利。',
           headers=('キー', '値', '雑音 σ'), labels=labels, groups=4, decimals=2,
           panels=(('同じ組で推定　C', (-6., 21.), [0, 5, 10, 15, 20]),
                   ('出力側を交換　X', (-2., 44.), [0, 10, 20, 30, 40]),
                   ('交換前後の差　C − X', (-24., 1.), [-20, -15, -10, -5, 0])),
           annotation='各系列で独立な2組の校正を使い、書き込み側と出力側の推定値の組み合わせだけを変更。右の負の値は元の組が D に有利に働いたことを表す。',
           caption='キーと値は指定後の隣接内積。各条件8,192シード。調整には補正前の推定値を使った2次式と、履歴ごとの理論平均を使った。',
           target=target or ROOT/'docs'/'crossed_estimates.png')


if __name__ == '__main__':
    plot()
