"""Compare the marked-state gate, its independent replication, and the saturation rule."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAGS = ('1', '8', '32', '128')


def values():
    def load(name, group):
        with (ROOT / name).open() as stream:
            return {(r[group], r['metric']): float(r['mean']) for r in csv.DictReader(stream)}

    first = load('marked_gate.csv', 'lag')
    repeat = load('gate_guard.csv', 'scope')
    rows = []
    for table, left, right in [(first, 'state', 'path'), (repeat, 'state', 'path'),
                               (repeat, 'guard', 'state')]:
        diff = [table[t, left]-table[t, right] for t in LAGS]
        np.testing.assert_allclose(np.mean(diff), table['all', left]-table['all', right], atol=1e-13)
        rows.append(diff)
    return 1000*np.array(rows)


def plot():
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, muted = '#102e42', '#415f71'
    colors = ['#16736f', '#4756a5', '#b04b1e']
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'font.size': 12, 'text.color': dark})
    fig = plt.figure(figsize=(12.8, 6.4))
    fig.text(.035, .918, '再帰状態を使う効果は、読み出す時点で変わる', size=20, weight='bold')
    fig.text(.035, .854, '横軸は平均二乗誤差の差。ゼロより左で改善、右で悪化。', size=13, color=muted)
    first, repeat, guard = values()
    labels = ['状態で選んだゲート − 系列だけのゲート', '上限を優先した併用 − 状態ゲート']
    lefts = [.105, .615]
    axes = [fig.add_axes([lefts[0], .19, .415, .493]), fig.add_axes([lefts[1], .19, .35, .493])]
    for j, ax in enumerate(axes):
        fig.text(lefts[j], .766, labels[j], size=14, weight='bold')
        ax.set_xlim(*[(-11.7, 2.6), (-1.15, 2.55)][j])
        ax.set_xticks([[-10, -8, -6, -4, -2, 0, 2], [-1, 0, 1, 2]][j])
        ax.set_ylim(-.5, 3.5)
        ax.set_yticks(np.arange(4), [t+'件後' for t in LAGS[::-1]])
        ax.tick_params(axis='both', colors=muted, length=0, pad=8, labelsize=11)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e0e9ee')
        ax.axvline(0, color='#506473', lw=1.3)
        for k in range(4):
            ax.axhline(k+.5, color='#e0e9ee', lw=.9)
    for i, (row, label) in enumerate(zip((first, repeat, guard),
                                         ('初回 197', '追試 198', '追試 198'), strict=True)):
        ax = axes[int(i == 2)]
        color = colors[i]
        fig.text(lefts[int(i == 2)]+.12*(i == 1), .704, '■  '+label, color=color, size=11)
        y = np.arange(3, -1, -1)+[.158, -.158, 0.][i]
        ax.barh(y, row, height=.226 if i != 2 else .315, color=color)
        for level, width in zip(y, row, strict=True):
            shift = (.17 if i != 2 else .045)*np.sign(width)
            ax.text(width+shift, level, f'{width:+.2f}'.replace('-', '−'), va='center',
                    ha='left' if width > 0 else 'right', color=color, size=11, weight='bold')
    fig.text(.035, .054, r'単位は $\times 10^{-3}$。左右の目盛は異なる。各8,192シード。件数は指定した値の後に追加した書き込み数。',
             color=muted, size=11.5)
    fig.savefig(ROOT / 'docs' / 'marked_gate.png', dpi=150, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
