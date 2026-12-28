"""Show the empirical decomposition along h and in the full linear space."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(sigma, case) for sigma in (.03, .30) for case in ('base', 'decay', 'write', 'both')]


def values(source=None):
    with (source or ROOT / 'projection_limit.csv').open() as handle:
        records = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}
    parts = []
    for sigma, case in CELLS:
        prefix = f'{case} sigma={sigma:.2f}'

        def comparison(name):
            return records['primary', prefix+' '+name]

        given, scalar, linear = [float(records[prefix+' lag=all', field]['mean'])
                                 for field in ('given', 'scalar', 'linear')]
        direction = scalar-linear
        scale = given-scalar
        checks = {'scalar_minus_linear': direction, 'given_minus_scalar': scale,
                  'given_minus_linear': given-linear, 'direction_minus_scale': direction-scale}
        for key, x in checks.items():
            np.testing.assert_allclose(x, float(comparison(key)['mean']), rtol=0., atol=2e-14)
        above = all(float(comparison(k)['joint_lower']) > 0
                    for k in ('given_minus_linear', 'direction_minus_scale'))
        parts.append([direction, scale, direction/(given-linear), float(above)])
    return np.array(parts)


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.patches import Patch

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, muted, grid = '#123148', '#425d70', '#dfe7eb'
    blue, gold = '#356398', '#e68a43'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark,
                         'xtick.color': muted, 'ytick.color': dark})
    fig = plt.figure(figsize=(12.2, 7.7))
    ax = fig.add_axes([.217, .236, .545, .498])
    direction, scale, ratio, above = values(source).T
    y = np.arange(8.)+np.repeat([0., .65], 4)
    ax.set_ylim(y[-1]+.6, -.6)
    ax.set_xlim(0., .2)
    ax.set_xticks(np.arange(0., .201, .04))
    ax.set_yticks(y, ['0.995 / 0.5', '0.980 / 0.5', '0.995 / 1', '0.980 / 1']*2)
    ax.tick_params(axis='both', length=0, pad=11, labelsize=11.5)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x', color=grid)
    ax.set_axisbelow(True)
    ax.barh(y, direction, height=.51, color=blue)
    ax.barh(y, scale, height=.51, left=direction, color=gold)
    for row, d, s, portion, significant in zip(y, direction, scale, ratio, above, strict=True):
        ax.text(1.087, row, f'{d+s:.4f}', transform=ax.get_yaxis_transform(),
                ha='center', va='center', size=11.5)
        ax.text(1.279, row, f'{portion:.1%}'+('' if significant else ' ※'),
                transform=ax.get_yaxis_transform(), ha='center', va='center',
                size=12, weight='bold', color=blue if significant else muted)
    for label, row in [('0.03', 1.5), ('0.30', 6.15)]:
        ax.text(-.292, row, label, transform=ax.get_yaxis_transform(), size=13.5, ha='center',
                va='center', weight='bold')
    ax.plot([-.338, 1.36], [4.325, 4.325], lw=1.1, color=grid,
            transform=ax.get_yaxis_transform(), clip_on=False)
    fig.text(.035, .922, '雑音が小さい4条件では、方向の制約による差が全体の約9割を占めた',
             size=17.3, weight='bold')
    fig.text(.035, .862, '真の隣接内積を使った読み出しから、向きを自由に選べる線形予測までの平均二乗誤差の差を分けた。',
             size=11.9, color=muted)
    for x, title in [(.057, '雑音'), (.148, '保持率 / 書き込み率'), (.49, '平均二乗誤差の差'),
                     (.809, '合計'), (.915, '方向の割合')]:
        fig.text(x, .766, title, ha='center', weight='bold', size=11.5)
    fig.legend(handles=[Patch(facecolor=blue, label='方向の制約による差  L − C'),
                        Patch(facecolor=gold, label='長さの決め方による差  E_H − L')],
               loc='center', bbox_to_anchor=(.494, .133), ncol=2, frameon=False,
               fontsize=11.6, columnspacing=3., handlelength=1.6)
    fig.text(.035, .058, '※ この条件では方向の割合が半分を超えるかを判定できなかった。割合は平均差の比で、方向の差と長さの差を直接比較した。',
             size=10.6, color=muted)
    fig.text(.035, .023, '実験209　16,384シード、4時点の平均。判定には80比較の95%同時区間を使用。', size=10.6, color=muted)
    fig.savefig(target or ROOT / 'docs' / 'projection_limit.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
