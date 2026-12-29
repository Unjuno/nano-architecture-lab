"""Compare improvement from sketches with the full metric and the 80% target."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .plot_contrast_grid import render
else:
    from plot_contrast_grid import render

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(str(j), a, r) for j in (1, 2, 4, 8)
         for a in ('0.93', '0.99') for r in ('-0.6', '+0.6')]


def values(source=None):
    with (source or ROOT/'history_rank.csv').open() as f:
        rows = {(x['scope'], x['metric']): x for x in csv.DictReader(f)}

    def value(rank, a, r):
        tag = f'a={a} r={r}'
        method = 'S'+rank
        baseline, full, compressed = [float(rows[tag+' lag=128 '+m, 'joint']['mean'])
                                      for m in ('I', 'T', method)]

        def contrast(name, sign, check):
            row = rows['primary', tag+' '+name]
            y, l, h = [sign*float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
            if sign < 0:
                l, h = h, l
            if not l <= y <= h or int(row['seeds']) != 4096:
                raise ValueError('invalid seed count or interval')
            np.testing.assert_allclose(y, check, rtol=0., atol=1.e-12)
            return y, l, h

        return (contrast('joint I_minus_'+method, 1, baseline-compressed),
                contrast('retain '+method, 1, .2*baseline+.8*full-compressed),
                contrast('joint '+method+'_minus_T', -1, full-compressed))

    return 1000.*np.array([value(*cell) for cell in CELLS]).transpose(1, 0, 2)


def plot(source=None, target=None):
    render(values(source),
           title='キーを8列で集計すると、4条件すべてで全行列の改善の8割を超えた',
           subtitle='指定した1件を保護して128件書いた後、新しい1件と過去190件の平均を足した二乗誤差で比較。正なら圧縮した方式が有利。',
           headers=('列数', 'キー', '値'), labels=CELLS,
           panels=[('一様な重みからの改善', (-85., 320.), [-50., 0., 100., 200., 300.]),
                   ('改善の8割を超えた量', (-258., 81.), [-200., -100., 0., 60.]),
                   ('全行列からの改善', (-303., 24.), [-300., -200., -100., 0.])],
           annotation='二乗誤差の差を1,000倍。点と線は4,096シードの平均と95%同時区間。キーと値は指定後の隣接内積。',
           caption='実験234　16次元のキー。4列で8割を超えたのは隣接キーの内積が0.99の2条件。8列は全行列より3条件で低誤差。',
           target=target or ROOT/'docs'/'history_rank.png', decimals=2, groups=4)


if __name__ == '__main__':
    plot()
