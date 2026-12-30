"""Reassign the third reading, holding fixed which noise sources need estimating."""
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
FIELDS = ('Fo_minus_Uo', 'Fw_minus_Uw', 'F_minus_U')


def values(source=None):
    with (source or ROOT/'read_schedule.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}

    def interval(key, group, case):
        a, r, s = case
        # The read-only control is common to H and P, including calibration draws.
        if key == 'Fo_minus_Uo':
            group = 'H'
        rec = rows[f'a={a} r={r} sigma={s} {group} {key}']
        return [1.e6*float(rec[k]) for k in ('mean', 'joint_lower', 'joint_upper')]

    return np.array([[interval(k, g, c) for g in 'HP' for c in CASES] for k in FIELDS])


def plot(source=None, target=None):
    labels = [(g+' / '+a, r.replace('-', '−'), s) for g in 'HP' for a, r, s in CASES]
    render(values(source), title='雑音を推定する場所と、3回目の読み出しを早めたときの誤差の変化',
           subtitle='3回と1回に分けたときの誤差から、各2回の誤差を引いた差と95%同時区間（×10⁻⁶）。負なら3回と1回が有利。',
           headers=('条件 / キー', '値', '雑音 σ'), labels=labels, groups=4, decimals=2,
           panels=(('出力側だけを推定', (-37., 3.5), [-30, -20, -10, 0]),
                   ('書き込み側だけを推定', (-9., 110.), [0, 25, 50, 75, 100]),
                   ('両方を推定', (-7., 87.), [0, 20, 40, 60, 80])),
           annotation='H は同じ書き込みを読む間に共通の雑音が残る。P はその分を4回共通に変更。出力側だけの推定は H と P で同じ値を使った。',
           caption='キーと値は指定後の隣接内積。片側だけを推定する場合、もう一方の分散は真値を使った。観測は各512成分。4,096シード。',
           target=target or ROOT/'docs'/'read_schedule.png')


if __name__ == '__main__':
    plot()
