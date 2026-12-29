"""Plot estimated responses and costs when noise moves into a protected write."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6')))
LEVELS = ('0.00', '0.25', '0.50', '0.75', '1.00')
FIELDS = ('response_minus_one', 'loss_C_minus_J', 'T_minus_R')


def values(source=None):
    with (source or ROOT/'noise_partition.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}

    def record(a, r, w, name):
        if w == '0.00' and name == 'T_minus_R':
            name = 'T_minus_J'
        row = rows[f'a={a} r={r} w={w} {name}']
        x = np.array([float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')])
        return 1.+x if name == 'response_minus_one' else 1000.*x

    return np.array([[[record(a, r, w, name) for w in LEVELS] for a, r in CASES] for name in FIELDS])


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.lines import Line2D

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    styles = [('#006f67', 'o', '-'), ('#b84d1a', 'o', '-'),
              ('#005785', 'D', '--'), ('#943963', 'D', '--')]
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    fig = plt.figure(figsize=(14.6, 8.3))
    fig.text(.031, .924, '総分散を保ったまま、雑音を書き込み側へ移すと何が変わるか',
             weight='bold', size=18.)
    fig.text(.031, .865, '左は最新の値への応答。中央は応答に制限を加えた費用。右は雑音が入る場所を取り違えたときの比較。', size=12., color=muted)
    fig.text(.031, .789, '隣接内積　キー ／ 値', color=muted, size=11.6)
    for i, ((a, r), (color, marker, ls)) in enumerate(zip(CASES, styles, strict=True)):
        pos = .235+.182*i
        fig.add_artist(Line2D([pos, pos+.034], [.797, .797], ls=ls, lw=2., color=color,
                              transform=fig.transFigure))
        fig.add_artist(Line2D([pos+.017], [.797], marker=marker, ms=6., color=color,
                              transform=fig.transFigure))
        fig.text(pos+.045, .789, f'{a} ／ {r}'.replace('-', '−'), size=11.8, weight='bold', color=color)
    panels = [('応答 t', 1., (.35, 1.88), np.arange(.5, 1.81, .25)),
              ('制限による誤差増加　C − J', 0., (-14., 220.), np.arange(0, 201, 50)),
              ('順に決定 − 読み出しと仮定　T − R', 0., (-375., 75.), np.arange(-300, 51, 100))]
    x = np.asarray(LEVELS, float)
    for j, ((title, base, limits, ticks), rows) in enumerate(zip(panels, values(source), strict=True)):
        ax = fig.add_axes([.062+.328*j, .251, .25, .415])
        ax.set_title(title, loc='center', pad=18, fontsize=12.5, weight='bold')
        ax.set_xlim(-.065, 1.065)
        ax.set_ylim(limits)
        ax.set_xticks(x, ('0', '0.25', '0.50', '0.75', '1'))
        ax.set_xlabel('書き込み側の分散 w', fontsize=10.5, labelpad=7, color=muted)
        ax.set_yticks(ticks)
        ax.tick_params(length=0, labelsize=10., pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color=grid)
        ax.set_axisbelow(True)
        ax.axhline(base, color='#68818e', lw=1.3, zorder=0)
        for i, ((color, marker, ls), data) in enumerate(zip(styles, rows, strict=True)):
            mean, lo, hi = data.T
            if not (limits[0] < lo.min() and hi.max() < limits[1] and np.all((lo <= mean) & (mean <= hi))):
                raise ValueError('check error bars and axis limits')
            # Slight offsets keep exactly tied costs visible.
            centers = x+(i-1.5)*.018
            ax.errorbar(centers, mean, yerr=[mean-lo, hi-mean], marker=marker, color=color,
                        ms=5., lw=1.8, ls=ls, capsize=3., elinewidth=1.55)
    fig.text(.031, .113, 'J は内訳を知って同時に選ぶ。C は応答を0〜1に制限。T は内訳を知ってゲートを先に選ぶ。R はすべて読み出し雑音と仮定する。', size=11.1, color=muted)
    fig.text(.031, .055, '中央と右の誤差差は1,000倍で、正なら右の方式が有利。点は平均、縦線は95%同時区間。同じ分散の点を左右に少しずらした。4,096シード。', size=10.8, color=muted)
    fig.savefig(target or ROOT/'docs'/'noise_partition.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
