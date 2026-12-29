"""Contrast the effect of limiting the transverse component after one and 128 writes."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(a, r) for a in ('0.93', '0.99') for r in ('-0.6', '+0.6')]


def values(source=None):
    with (source or ROOT/'turn_limit.csv').open() as f:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(f)}

    def value(lag, mode, a, r):
        tag = f'a={a} r={r} lag={lag}'
        row = rows['primary', f'{tag} joint {mode}_minus_L']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        left, right = [float(rows[tag+' '+m, 'joint']['mean']) for m in (mode, 'L')]
        if not lo <= mean <= hi or int(row['seeds']) != 4096:
            raise ValueError('invalid seed count or interval')
        np.testing.assert_allclose(mean, left-right, rtol=0., atol=1.e-12)
        return mean, lo, hi

    return np.array([[[value(lag, mode, *pair) for pair in CELLS]
                      for lag in (1, 128)] for mode in 'MR'])


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': muted})
    data = values(source)
    fig = plt.figure(figsize=(13.5, 8.2))
    fig.text(.037, .923, '書き込みの直交成分をどこまで残すかで、短期と長期の順位が逆になる', weight='bold', size=16.5)
    fig.text(.037, .858, '各方式の誤差から、一部だけ残す L の誤差を引いた。正なら L のほうが低誤差。各行は指定後の隣接キーと隣接値の内積。',
             size=11.6, color=muted)
    limits = [(-.4, .08), (-.65, 7.55), (-.07, .3), (-.49, .06)]
    ticks = [[-.4, -.3, -.2, -.1, 0.], [0., 2., 4., 6.],
             [0., .1, .2, .3], [-.4, -.3, -.2, -.1, 0.]]
    for i, (names, rows) in enumerate(zip(('制限しない M − L', 'すべて除く R − L'), data, strict=True)):
        y = .555-.323*i
        fig.text(.039, y+.229, names, weight='bold', size=12.2, color=ink)
        for j, group in enumerate(rows):
            idx = i*2+j
            ax = fig.add_axes([.134+.465*j, y, .273, .183])
            ax.set_title(('1件後', '128件後')[j], pad=12, weight='bold', fontsize=12.4)
            ax.set_xlim(*limits[idx])
            ax.set_ylim(3.5, -.5)
            ax.set_yticks(range(4), [f'{a}    {r}'.replace('-', '−') for a, r in CELLS])
            ax.set_xticks(ticks[idx])
            ax.tick_params(length=0, labelsize=10.4, pad=8)
            ax.spines[:].set_visible(False)
            ax.grid(axis='x', color=grid)
            ax.axvline(0, color='#819aa9', lw=1.3)
            ax.axhline(1.5, color=grid, lw=1.2)
            ax.text(-.16, 1.06, 'キー　 値', color=muted, ha='center', transform=ax.transAxes, size=10.3)
            for k, (mean, lo, hi) in enumerate(group):
                if not limits[idx][0] < lo <= mean <= hi < limits[idx][1]:
                    raise ValueError('out of range interval')
                color = '#007664' if lo > 0 else '#a34422' if hi < 0 else '#617585'
                ax.barh(k, mean, height=.42, color=color, alpha=.18)
                ax.errorbar(mean, k, xerr=[[mean-lo], [hi-mean]], fmt='o', color=color,
                            capsize=4., elinewidth=1.8, ms=5.)
                ax.text(1.04, k, f'{mean:+.4f}'.replace('-', '−'), va='center', color=color,
                        transform=ax.get_yaxis_transform(), size=10.8, weight='bold')
    fig.text(.037, .107, '誤差は新しい1件と過去の平均の和。4,096シードの平均と95%同時区間。横軸の目盛りはパネルごとに異なる。',
             color=muted, size=11.)
    fig.text(.037, .053, '実験233　キー16次元、値32次元。指定した1件の読み出しを保護し、各方式は自分の主状態で更新方向を求めた。',
             color=muted, size=10.8)
    fig.savefig(target or ROOT/'docs'/'turn_limit.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
