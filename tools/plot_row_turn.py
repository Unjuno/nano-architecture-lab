"""Exact two-row reversal and direct paired mean differences in the random histories."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATHS = {'pulse': ('0.93', '−0.60'), 'boundary': ('0.93', '境界'),
         'mild': ('0.93', '−0.30'), 'oblique': ('0.50', '−0.60'), 'positive': ('0.93', '+0.10')}
WIDTHS = (17, 24, 64)


def values(source=None):
    with (source or ROOT / 'row_turn.csv').open() as f:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(f)}
    result = []
    for p in WIDTHS:
        for name in PATHS:
            key = f'p={p} {name}'
            row = table['primary', key+' full_minus_half']
            x, left, right = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
            if not -4.8 < left*1000 <= x*1000 <= right*1000 < 21.5 or int(row['seeds']) != 8192:
                raise ValueError('unexpected interval or sample size')
            expected = float(table[key, 'full']['mean'])-float(table[key, 'half']['mean'])
            np.testing.assert_allclose(x, expected, rtol=0., atol=1.e-14)
            result.append([x, left, right])
    return 1000*np.asarray(result)


def illustration(b):
    return (.8*b)**2/((.995*(1.-b)-.6*b)**2+(.8*b)**2)


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    blue, orange, gray = '#006d7b', '#ae4b22', '#6b7f89'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': muted})
    fig = plt.figure(figsize=(13.6, 8.3))
    fig.text(.035, .92, '強く上書きするほど復元しにくくなるとは限らない', weight='bold', size=18.)
    fig.text(.035, .865, '書き込み直後の状態の行を自由に組み合わせて指定値に近づけた。誤差が大きいほど復元が難しい。',
             color=muted, size=12)
    fig.text(.035, .781, '2行の例での最小二乗誤差', weight='bold', size=13.5)
    fig.text(.493, .781, '合成系列での平均差　完全上書き − 書き込み率0.5', weight='bold', size=13.5)
    ax = fig.add_axes([.075, .31, .335, .395])
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', color=grid)
    ax.set_yticks([0, .25, .5, .75, 1.])
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.set(xlim=(-.02, 1.03), ylim=(-.02, 1.08))
    ax.tick_params(length=0, pad=7, labelsize=10.)
    ax.set_xlabel('書き込み率', size=11, color=muted, labelpad=7)
    x = np.linspace(0., 1., 601)
    ax.plot(x, illustration(x), color=blue, lw=2.65)
    for b, xy, label, color, ha in [
        (.5, (.24, .77), '0.5 で 0.804', blue, 'center'),
        (.995/1.595, (.624, 1.075), '約0.624 で最大 1.000', orange, 'center'),
        (1., (.97, .49), '1 で 0.640', blue, 'right')]:
        v = illustration(b)
        ax.vlines(b, 0, v, color=color, lw=1., linestyle=':', alpha=.72)
        ax.scatter(b, v, s=59, color=color, edgecolors='white', zorder=4)
        ax.annotate(label, (b, v), xy, textcoords='data', ha=ha, va='center',
                    color=color, weight='bold', size=11)
    fig.text(.035, .18, '指定値と新しい値の内積が −0.6 の例。', size=11, color=muted)
    fig.text(.035, .134, '中間の率では元の値と新しい値の成分が打ち消し合う。', size=11, color=muted)
    top, bot = .692, .17
    for x, title in zip([.514, .568, .627, .799, .941],
                        ['次元', 'キー', '値', '誤差の差 × 1,000', '平均差'], strict=True):
        fig.text(x, .726, title, ha='center', weight='bold', size=10.7)
    ax = fig.add_axes([.677, bot, .221, top-bot])
    ax.set_xlim(-4.8, 21.5)
    ax.set_xticks([-4, 0, 5, 10, 15, 20])
    ax.set_yticks([])
    ax.set_ylim(14.5, -.5)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x', color=grid)
    ax.tick_params(length=0, pad=7, labelsize=10.)
    ax.axvline(0., color='#819aa9', lw=1.2)
    for i in (4.5, 9.5):
        ax.plot([-.83, 1.31], [i, i], transform=ax.get_yaxis_transform(), color=grid,
                lw=1.2, clip_on=False)
    for i, (v, low, high) in enumerate(values(source)):
        y = top-(i+.5)*(top-bot)/15
        a, r = list(PATHS.values())[i % 5]
        if i % 5 == 2:
            fig.text(.514, y, str(WIDTHS[i//5]), ha='center', va='center', weight='bold', size=12.)
        for at, label in ((.568, a), (.627, r)):
            fig.text(at, y, label, ha='center', va='center', size=10.6)
        col = orange if high < 0 else blue if low > 0 else gray
        ax.errorbar(v, i, xerr=[[v-low], [high-v]], fmt='o', color=col, ms=5.1,
                    elinewidth=1.4, capsize=3.)
        fig.text(.973, y, f'{v:+.3f}'.replace('-', '−'), ha='right', va='center',
                 color=col, size=10.5, weight='bold')
    fig.text(.035, .065, '実験227　右は8,192シード。横線は95%同時区間。灰色はゼロを含む。次元は値の次元、キーと値は隣接内積。境界は約 −0.535。',
             size=10.55, color=muted)
    fig.savefig(target or ROOT / 'docs' / 'row_turn.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
