"""Exact and bounded writes to protect a single marked value."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANGLES = ('0.5000', '0.9300', '0.9900', '0.9999')
CORRS = ('−0.6', '+0.6')
CELLS = [(a, r) for a in ANGLES for r in CORRS]


def values(source=None):
    with (source or ROOT/'guarded_tradeoff.csv').open() as stream:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(stream)}

    def item(label, pair):
        left, right = pair
        row = table['primary', label+f' joint {left}_minus_{right}']
        point, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= point <= hi or int(row['seeds']) != 8192:
            raise ValueError('unexpected experiment size or interval')

        def total(mode):
            return sum(float(table[label+' '+mode, k]['mean']) for k in ('old', 'new'))

        np.testing.assert_allclose(point, total(left)-total(right), rtol=0., atol=1.e-10)
        return point, lo, hi

    labels = [f'a={a} r={r}'.replace('−', '-') for a, r in CELLS]
    return np.array([[item(label, pair) for label in labels] for pair in ['OU', 'IH', 'IM']])


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dbe5eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink, 'xtick.color': muted})
    fig = plt.figure(figsize=(13.65, 8.35))
    fig.text(.037, .927, '指定値を守るとき、新しい値を正確に書くほうが有利とは限らない', weight='bold', size=17)
    fig.text(.037, .865, '新しい1件の二乗誤差と、過去63件の平均二乗誤差を足した値の差。正なら右側の方式が有利。指定値の誤差はこの和に含めない。',
             size=11.3, color=muted)
    labels = [('正確な更新 O − 上限付き U', .166, .237), ('一様 I − 履歴 H', .505, .156),
              ('一様 I − 主状態 M', .752, .156)]
    top, bottom = .745, .25
    for x, label in zip((.059, .123), ('キー', '値'), strict=True):
        fig.text(x, .777, label, weight='bold', size=11.6, ha='center')
    for i, (a, r) in enumerate(CELLS):
        y = top-(i+.5)*(top-bottom)/8.
        fig.text(.059, y, a, weight='bold', size=11., va='center', ha='center')
        fig.text(.123, y, r, size=11., va='center', ha='center')
    for i, (rows, (label, x, width)) in enumerate(zip(values(source), labels, strict=True)):
        fig.text(x+.5*width+.027, .777, label, weight='bold', size=12., ha='center')
        ax = fig.add_axes([x, bottom, width, top-bottom])
        if i == 0:
            ax.set_xscale('symlog', linthresh=.003)
            ax.set_xlim(-.75, 1100.)
            ax.set_xticks([-.1, -.01, 0., .01, .1, 1., 10., 100., 1000.],
                          ['−0.1', '−0.01', '0', '0.01', '0.1', '1', '10', '100', '1000'])
        else:
            ax.set_xlim(-.05, 1.2)
            ax.set_xticks([0., .3, .6, .9, 1.2])
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(7.5, -.5)
        ax.minorticks_off()
        ax.tick_params(length=0., labelsize=9.6, pad=7.)
        ax.grid(axis='x', color=grid)
        ax.axvline(0., lw=1.3, color='#7692a2')
        ax.patch.set_visible(False)
        if i == 0:
            for y in (1.5, 3.5, 5.5):
                ax.plot([-.58, 3.44], [y, y], lw=1.3, color=grid, transform=ax.get_yaxis_transform(),
                        clip_on=False)
        for j, (v, a, b) in enumerate(rows):
            if not ax.get_xlim()[0] < a <= v <= b < ax.get_xlim()[1]:
                raise ValueError('interval not within plotting range')
            color = '#007664' if a > 0 else '#a34422' if b < 0 else '#617585'
            ax.errorbar(v, j, xerr=[[v-a], [b-v]], fmt='o', color=color, capsize=3., elinewidth=1.6, ms=5.3)
            dx = .086 if i == 0 else .068
            fig.text(x+width+dx, top-(j+.5)*(top-bottom)/8., f'{v:+.4f}'.replace('-', '−'),
                     ha='right', va='center', size=10.4, weight='bold', color=color)
    fig.text(.037, .146, '左はゼロ付近を除き対数目盛。キーと値の列は指定直後の隣接内積。H は過去のキー、M は状態行列から書き戻す方向を決める。',
             color=muted, size=10.9)
    fig.text(.037, .078, '実験231　8,192シード。横線は95%同時区間。追加の書き込みは1件。図の5方式は指定値を減衰補正後に復元できる。',
             color=muted, size=10.9)
    fig.savefig(target or ROOT/'docs'/'guarded_tradeoff.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
