"""Plot the read length constraint and its measured impact in experiment 207."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ('base', 'decay', 'write', 'both')


def values(source=None):
    with (source or ROOT / 'energy_gate.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    means = {(r['scope'], r['metric']): float(r['mean']) for r in rows}
    losses = np.array([[means[name+' lag=all', key] for name in CASES] for key in
                       ('linear', 'R_capped', 'R_gated', 'R_raw_limit')])
    expected = [means['primary', name+'_gated_minus_capped_R'] for name in CASES]
    np.testing.assert_allclose(losses[2]-losses[1], expected, rtol=0., atol=2e-14)
    return losses


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.patches import Rectangle

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, slate = '#102e42', '#425d70'
    navy, teal, rust = '#395995', '#00776b', '#b14a17'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark,
                         'xtick.color': slate, 'ytick.color': dark})
    c, e, g, limited = values(source)
    fig = plt.figure(figsize=(12, 6.05))
    ax = fig.add_axes([.161, .222, .537, .471])
    ax.set_xlim(.34, .72)
    ax.set_ylim(3.5, -.5)
    ax.set_yticks(np.arange(4), ['0.995 / 0.5', '0.980 / 0.5', '0.995 / 1', '0.980 / 1'])
    ax.set_xticks(np.arange(.35, .71, .05))
    ax.tick_params(axis='both', labelsize=11.5, length=0, pad=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x', color='#dde5e8', lw=.8)
    ax.set_axisbelow(True)
    for y in range(4):
        ax.plot([c[y], e[y]], [y, y], color='#cad8e4', lw=2, zorder=1)
        ax.plot([e[y], g[y]], [y, y], color=rust, lw=2, zorder=1)
    for offset, color, marker, text, row in [
            (0., navy, '^', '線形予測 C', c), (-.038, teal, 'o', '単位長まで E', e),
            (.038, rust, 's', '通常の長さでも制限 G', g)]:
        ax.scatter(row, np.arange(4)+offset, s=76, color=color, marker=marker, edgecolor='white',
                   linewidth=1., label=text, zorder=3)
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(.52, -.283), fontsize=11,
              handletextpad=.3, columnspacing=1.6)
    table = fig.add_axes([.715, .222, .261, .471])
    table.set_xlim(0., 1.)
    table.set_ylim(3.5, -.5)
    table.axis('off')
    for i, rate in enumerate(limited):
        table.text(.17, i, f'{g[i]-e[i]:+.4f}', color=rust, fontsize=12, ha='center', va='center')
        table.add_patch(Rectangle((.415, i-.109), .33, .218, facecolor='#eef2f5'))
        table.add_patch(Rectangle((.415, i-.109), .33*rate, .218, facecolor=slate))
        table.text(.975, i, f'{rate*100:.1f}%', ha='right', va='center', fontsize=11.5)
    fig.text(.033, .906, '通常の読み出しより大きい出力を許すと、4条件で誤差が下がった',
             fontsize=17.5, weight='bold')
    fig.text(.033, .83, 'E と G は同じ向きで読み出す。G には通常の読み出しの長さを超えないという制限がある。',
             fontsize=12.3, color=slate)
    for x, label in ((.079, '保持率 / 書き込み率'), (.429, '平均二乗誤差（左ほど小さい）'),
                     (.76, '差 G − E'), (.893, '制限が効いた割合')):
        fig.text(x, .726, label, weight='bold', fontsize=11.3, ha='center')
    fig.text(.033, .039, '実験207　16,384シードと4時点の平均。E と G は書き込み前の予測、C は真の相関と二次モーメントを使う。',
             size=10.7, color=slate)
    fig.savefig(target or ROOT / 'docs' / 'energy_gate.png', dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
