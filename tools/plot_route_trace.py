"""Published and descriptive contrasts for the one-time routing test."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPARISONS = ('F_minus_T', 'R_minus_T', 'S_minus_T', 'X_minus_T')


def values(source=None):
    with (source or ROOT / 'route_trace.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}
    contrasts, timeline = [], []
    for beta in (.5, 1.):
        name = f'beta={beta:.1f}'
        overall = []
        for key in COMPARISONS:
            row = rows['primary', name+' '+key]
            overall.append([float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')])
        contrasts.append(overall)
        parts = []
        for t in (1, 8, 32, 128):
            scope = name+f' lag={t}'
            parts.append(float(rows[scope, 'write']['mean'])-float(rows[scope, 'sign_rule']['mean']))
        np.testing.assert_allclose(np.mean(parts), overall[0][0], atol=2e-14, rtol=0.)
        timeline.append(parts)
    return np.array(contrasts)*1000, np.array(timeline)*1000


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.lines import Line2D

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, muted, grid = '#122e43', '#425d70', '#dfe7eb'
    green, orange = '#00796b', '#b75223'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark,
                         'xtick.color': muted, 'ytick.color': dark, 'axes.unicode_minus': True})
    overall, parts = values(source)
    fig = plt.figure(figsize=(12.6, 7.1))
    left = fig.add_axes([.154, .245, .306, .461])
    right = fig.add_axes([.605, .245, .33, .461])
    left.set_xlim(-10, 8)
    left.set_xticks([-10, -5, 0, 5])
    right.set_xlim(-80, 27)
    right.set_xticks([-80, -60, -40, -20, 0, 20])
    left.set_yticks(np.arange(4), ['書き込み F', '予測 R', 'キー選択 S', '符号交換 X'])
    right.set_yticks(np.arange(4), ['1件後', '8件後', '32件後', '128件後'])
    for ax in (left, right):
        ax.set_ylim(3.55, -.55)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color=grid, lw=.9)
        ax.axvline(0., color='#8698a3', lw=1.1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=11.4, pad=9)
    handles = []
    for i, (color, marker, label) in enumerate([(green, 'o', '書き込み率 0.5'),
                                                (orange, 's', '書き込み率 1')]):
        y = np.arange(4)+(i-.5)*.31
        mean, low, high = overall[i].T
        left.errorbar(mean, y, xerr=[mean-low, high-mean], fmt=marker, markersize=6.9,
                      color=color, elinewidth=1.9, capsize=3.8, lw=0.)
        handles.append(Line2D([], [], lw=0., marker=marker, color=color, label=label, markersize=8))
        for j, h in enumerate(parts[i]):
            right.plot([0., h], [y[j], y[j]], color=color, lw=2.5)
            right.scatter([h], [y[j]], marker=marker, color=color, s=43, zorder=3)
            # Keep values inside the axes on the negative side for the large first reversal.
            right.text(h+(-2.8 if h < 0 else 2.8), y[j], f'{h:+.1f}'.replace('-', '−'),
                       va='center', ha='right' if h < 0 else 'left', fontsize=10.5, color=color)
    fig.text(.032, .914, '書き込み率1での平均の悪化は、指定直後の1件で生じた',
             weight='bold', size=18)
    fig.text(.032, .842, 'キーと予測の符号で方向を選ぶ T と比較した。右ほど T が低誤差、左ほど T が高誤差。差はすべて千倍して表示。',
             color=muted, size=12.1)
    fig.text(.235, .744, '4時点の平均　各方式 − T', ha='center', size=13, weight='bold')
    fig.text(.737, .744, '時点別の内訳　F − T', ha='center', size=13, weight='bold')
    fig.legend(handles=handles, frameon=False, ncol=2, loc='center', bbox_to_anchor=(.5, .135),
               handletextpad=.1, columnspacing=2.3, fontsize=12.2)
    fig.text(.032, .05, '実験210　32,768シード。左の横線は12比較の95%同時区間。点より短い場合もある。右の時点別の平均差は記述用。',
             color=muted, size=11.1)
    fig.savefig(target or ROOT / 'docs' / 'route_trace.png', dpi=130, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
