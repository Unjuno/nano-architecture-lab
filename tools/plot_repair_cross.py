"""Fraction of the mean U to X gap recovered by feasibility projection."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('4', '16', '64', '256'), ('0.5', '1.0'), ('0.03', '0.30')))


def values(source=None):
    with (source or ROOT/'repair_cross.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    share = np.empty((len(CASES), 2))
    for i, (p, b, s) in enumerate(CASES):
        for j, name in enumerate(('risk', 'loss')):
            tag = f'p={p} beta={b} sigma={s} {name}_'
            up, px, half = [float(rows[tag+k]['mean']) for k in ('U_minus_P', 'P_minus_X', 'half')]
            if not (up > 0. and px > 0. and abs(.5*(up-px)-half) < 1.e-12):
                raise ValueError('invalid recovery fraction')
            share[i, j] = up/(up+px)
    return share


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    first, second = '#007565', '#b54825'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    fig = plt.figure(figsize=(13., 9.1))
    fig.text(.04, .93, '内積の補正で埋まった差は、出力の長さを制限すると半分に届かない',
             weight='bold', size=17)
    fig.text(.04, .874, '片方だけ実測した U と両方を実測した X の誤差の差を100%とし、補正した P がその何%を埋めたかを示す。',
             size=11.7, color=muted)
    shares = values(source)
    ax = fig.add_axes([.25, .173, .471, .592])
    ax.set_xlim(-2, 102)
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_ylim(len(CASES)-.5, -.5)
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=10., pad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x', color=grid)
    ax.axvline(50, color='#607f94', ls='--', lw=1.4)
    for x, title, c in zip([.065, .139, .207, .485, .788, .902],
                           ['値次元', '書込率', '雑音', '平均差の比率（%）', '制限前', '制限後'],
                           [ink]*4+[first, second], strict=True):
        fig.text(x, .795, title, color=c, fontsize=11.7, ha='center', weight='bold')
    for i, ((p, b, s), (before, after)) in enumerate(zip(CASES, shares*100., strict=True)):
        y = .765-.592*(i+.5)/len(CASES)
        if i and i % 4 == 0:
            ax.plot([-.43, 1.50], [i-.5]*2, color=grid, transform=ax.get_yaxis_transform(),
                    lw=1.3, clip_on=False)
        for x, label in zip([.065, .139, .207], (p, b, s), strict=True):
            fig.text(x, y, label, va='center', ha='center', size=10.8, weight='bold' if x < .1 else 'normal')
        ax.plot([before, after], [i-.12, i+.12], color='#b7cdd5', lw=1.8)
        for x, t, pos, c, marker in [(.788, before, i-.12, first, 'o'), (.902, after, i+.12, second, 'D')]:
            ax.scatter(t, pos, color=c, edgecolor='white', s=58, marker=marker, lw=.75, zorder=4)
            fig.text(x, y, f'{t:.2f}%', color=c, weight='bold', size=10.7, ha='center', va='center')
    fig.text(.04, .079, '制限前は条件付きの期待誤差、制限後は実際に読み出した二乗誤差。どちらも4時点の平均。点は比率の記述値。', size=10.8, color=muted)
    fig.text(.04, .035, '半分を超えたかは、4,096シードの差 (U + X) / 2 − P の95%同時区間で判定した。制限前は4条件、制限後は0条件。', size=10.8, color=muted)
    fig.savefig(target or ROOT/'docs'/'repair_cross.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
