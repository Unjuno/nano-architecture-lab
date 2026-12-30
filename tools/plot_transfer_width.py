"""Exchange contrasts and partial transfers in experiments 208 and 241."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('one_gap', 'skipped_gap', 'zero_gap', 'pre_gap')
GROUPS = ('one', 'skipped', 'zero')


def values(source=None, previous=None):
    with (previous or ROOT/'width_selection.csv').open() as f:
        old, = (r for r in csv.DictReader(f) if r['metric'] == 'one_gap')
    with (source or ROOT/'transfer_width.csv').open() as f:
        rows = list(csv.DictReader(f))
    current = {r['metric']: r for r in rows}
    if (len(current) != len(rows) or old['scope'] != 'secondary'
            or current['one_gap']['scope'] != 'primary'
            or any(current[m]['scope'] != 'secondary' for m in METRICS[1:])):
        raise ValueError('incorrect primary or secondary labels')
    chosen = [old]+[current[k] for k in METRICS]
    intervals = np.array([[float(r[k]) for k in ('mean', 'lower', 'upper')] for r in chosen])*1.e9
    if not (np.all(intervals[:, 1] <= intervals[:, 0]) and np.all(intervals[:, 0] <= intervals[:, 2])):
        raise ValueError('misordered limits')
    coefficients = np.array([[float(current[name+'_'+k]['mean']) for k in ('slope', 'curvature')]
                             for name in GROUPS])*1.e9
    np.testing.assert_allclose(coefficients.sum(1), -intervals[1:4, 0], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(coefficients[0], coefficients[1:].sum(0), atol=1.e-9, rtol=0.)
    return intervals, coefficients


def plot(source=None, target=None, previous=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid, green, blue, clay = '#103145', '#415e70', '#dce6eb', '#007664', '#34699c', '#aa4828'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    intervals, coef = values(source, previous)
    fig = plt.figure(figsize=(13.7, 7.7))
    fig.text(.037, .918, '見送り後、片方だけに残った幅を相手に移すと誤差はどう変わるか',
             fontsize=17, weight='bold')
    fig.text(.037, .857, '同じキーとゲートで、値だけを引き直した2行を比較。左右とも元の配分が有利な側を負にそろえた。',
             fontsize=11.8, color=muted)
    fig.text(.037, .768, '全交換との平均差と95%区間', fontsize=13, weight='bold')
    fig.text(.611, .768, '一部だけ移したときの平均差', fontsize=13, weight='bold')
    left = fig.add_axes([.204, .274, .269, .438])
    right = fig.add_axes([.637, .274, .319, .438])
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=8, labelsize=10.4)
    left.set_yticks(range(5), ['208　副次比較', '241　主比較', '相手が見送り', '相手の初期幅がゼロ', '最適化する前の幅'])
    left.set_ylim(4.55, -.55)
    left.set_xlim(min(0., intervals[:, 1].min())-1., max(0., intervals[:, 2].max())+1.)
    left.axvline(0., color=muted, lw=1.)
    left.grid(axis='x', color=grid)
    left.axhline(1.5, -.61, 1.33, color=grid, lw=1.2, clip_on=False)
    left.set_xlabel('本人のまま − 交換後（×10⁻⁹）', labelpad=10., color=muted)
    palette = [muted, green, blue, clay, muted]
    for i, (mean, low, high) in enumerate(intervals):
        left.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt='o', ms=7.,
                      color=palette[i], capsize=4., lw=2.)
        left.text(1.29, i, f'{mean:+.3f}'.replace('-', '−'), ha='right', va='center',
                  color=palette[i], weight='bold', transform=left.get_yaxis_transform(), size=11.)
    x = np.linspace(0., 1., 201)
    right.grid(axis='both', color=grid)
    right.set_xlim(-.025, 1.025)
    right.set_xticks([0., .25, .5, .75, 1.], ['0%', '25%', '50%', '75%', '100%'])
    right.set_xlabel('相手に移す割合', labelpad=10., color=muted)
    right.set_ylabel('本人のまま − 移動後（×10⁻⁹）', color=muted, labelpad=7.)
    for (slope, curve), label, color, style in zip(coef, ['全体', '見送り', '初期幅ゼロ'],
                                                    palette[1:4], ['-', '--', ':'], strict=True):
        right.plot(x, -x*(slope+x*curve), label=label, color=color, lw=2.5, ls=style)
    right.legend(loc='best', frameon=True, framealpha=.94, edgecolor='none', fontsize=10.)
    fig.text(.037, .105, '実験241の主比較は個別95%区間。その他は各実験の副次比較の95%同時区間。右の曲線は実験241の平均で、区間は示していない。',
             size=10.6, color=muted)
    fig.text(.037, .052, '見送りと初期幅ゼロは、どちらも全対象行を分母にした寄与。2つを足すと実験241の主比較になる。最下段は連続最適化の前に交換した対照。',
             size=10.6, color=muted)
    fig.savefig(target or ROOT/'docs'/'transfer_width.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
