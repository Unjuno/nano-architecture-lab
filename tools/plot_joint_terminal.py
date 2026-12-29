"""Trade-off from removing the response limit, on two separate noise scales."""
import csv
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6'), 'AB'))
LEVELS = ('0.30', '1.00')
FIELDS = ('new_C_minus_J', 'past_C_minus_J', 'C_minus_J')


def values(source=None):
    with (source or ROOT/'joint_terminal.csv').open() as f:
        data = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[[1000.*float(data[f'a={a} r={r} {p} sigma={s} {field}'][k])
                        for k in ('mean', 'joint_lower', 'joint_upper')]
                       for a, r, p in CASES] for field in FIELDS] for s in LEVELS])


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, rule = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    fig = plt.figure(figsize=(14., 10.))
    fig.text(.035, .94, '最新のキーへの応答を1より大きくできると、何が変わるか', weight='bold', size=17.5)
    fig.text(.035, .887, '応答を0〜1に制限した誤差から、制限を外した誤差を引く。正なら制限を外すと改善、負なら悪化。', size=12., color=muted)
    header_x = (.058, .115, .166)
    for x, name in zip(header_x, ('キー', '値', '履歴'), strict=True):
        fig.text(x, .83, name, ha='center', weight='bold', size=11.)
    for i, title in enumerate(('最新の値', '過去の値', '合計')):
        fig.text(.332+.254*i, .83, title, ha='center', weight='bold', size=13.5)
    axes = ((-10., 18., [-8, 0, 8, 16]), (-118., 306., [-100, 0, 100, 200, 300]))
    for h, block in enumerate(values(source)):
        y0 = .50-.36*h
        fig.text(.035, y0+.281, f'雑音の尺度 σ = {LEVELS[h]}', weight='bold', size=11.5)
        xmin, xmax, ticks = axes[h]
        for idx, (a, r, prior) in enumerate(CASES):
            y = y0+.258*(1.-(idx+.5)/len(CASES))
            for x, label in zip(header_x, (a, r.replace('-', '−'), prior), strict=True):
                fig.text(x, y, label, ha='center', va='center', size=11.)
        for i, column in enumerate(block):
            ax = fig.add_axes([.207+i*.254, y0, .178, .258])
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(7.5, -.5)
            ax.set_xticks(ticks)
            ax.set_yticks([])
            ax.tick_params(length=0, labelsize=10., pad=7)
            ax.spines[:].set_visible(False)
            ax.patch.set_visible(False)
            ax.grid(axis='x', color=rule)
            ax.axvline(0., color='#819aa9', lw=1.2)
            for index, (x, lo, hi) in enumerate(column):
                if not xmin < lo <= x <= hi < xmax:
                    raise ValueError('invalid interval or axis limits')
                if not i and index and not index % 2:
                    ax.plot([-1., 4.25], [index-.5]*2, transform=ax.get_yaxis_transform(),
                            color=rule, lw=1., clip_on=False)
                color = '#007664' if lo > 0. else '#a34422' if hi < 0. else '#617585'
                ax.plot([0, x], [index, index], color=color, lw=2.4, alpha=.35)
                ax.errorbar(x, index, xerr=[[x-lo], [hi-x]], fmt='o', ms=5.6, capsize=3.5,
                            color=color, elinewidth=1.5)
                ax.text(1.369, index, f'{x:+.2f}'.replace('-', '−'), ha='right', va='center',
                        transform=ax.get_yaxis_transform(), size=10.7, weight='bold', color=color)
    fig.text(.035, .064, '点は平均差の1,000倍。ひげは95%同時区間で、狭いと点に隠れる。上下の横軸の目盛りは異なる。各4,096シード。', size=11., color=muted)
    fig.text(.035, .023, 'キーと値は指定後の隣接内積。最後の1件の直前まで、A は全行列、B は8列で過去のキーを集計。両方式とも最新の出力ゲートは調整する。', size=10.4, color=muted)
    fig.savefig(target or ROOT/'docs'/'joint_terminal.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
