"""Compare true and estimated cosine terms and the orthogonal read at the first step."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATES = ('0.50', '0.75', '0.90', '0.99', '1.00')


def values(source=None):
    with (source or ROOT / 'first_correlation.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def difference(b, left, right):
        cell = f'sigma=0.03 b={b}'
        mean = float(rows[cell, left]['mean'])-float(rows[cell, right]['mean'])
        if b == '1.00' and right == 'P':
            np.testing.assert_allclose(float(rows[cell, 'P']['mean']), float(rows[cell, 'H']['mean']),
                                       atol=1e-15, rtol=0.)
            if left == 'H':
                return (0., 0., 0.)
            return -np.array(difference(b, 'H', 'T'))[[0, 2, 1]]
        key = left+'_minus_'+right.removeprefix('blank_')
        row = rows['primary', cell+' '+key]
        m, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        if not (lo <= m <= hi and int(row['seeds']) == 16384):
            raise ValueError('invalid interval')
        np.testing.assert_allclose(mean, m, rtol=0., atol=1e-14)
        return m, lo, hi

    return 1000*np.array([[difference(b, l, r) for b in RATES] for l, r in
                          [('H', 'X'), ('blank_H', 'blank_X'), ('H', 'P'), ('T', 'P')]])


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
    fig = plt.figure(figsize=(12.8, 7.1))
    fig.text(.033, .91, '真の内積を使っても、強い上書きの直後に誤差が増えた', size=17.4, weight='bold')
    fig.text(.033, .837, '左は新しい値の項を加えた効果。右は新しいキーに直交する方向で読む効果。正なら改善、負なら悪化。',
             size=11.9, color=muted)
    x = np.arange(5)
    for j, (title, legends, limits, ticks) in enumerate([
        ('真の内積で直後の項を加える', ('履歴あり　H − X', '2件だけ　H − X'), (-151, 27), range(-140, 21, 20)),
        ('直交する方向 P に変える', ('元が H　H − P', '元が T　T − P'), (-14, 83), range(-10, 81, 10))]):
        pos = .073+j*.484
        fig.text(pos+.20, .746, title, ha='center', size=13.1, weight='bold')
        ax = fig.add_axes([pos, .226, .402, .42])
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.set_xlim(-.42, 4.42)
        ax.set_xticks(x, RATES)
        ax.set_xlabel('指定直後の書き込み率', labelpad=11, fontsize=11.4, color=ink)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10.35, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=grid)
        ax.axhline(0., color='#819aa9', lw=1.3)
        for h, (color, shape) in enumerate([('#087964', 'o'), ('#a54222', 's')]):
            m, l, u = data[2*j+h].T
            ax.errorbar(x, m, yerr=(m-l, u-m), fmt=shape+'-', color=color, label=legends[h],
                        capsize=3.7, elinewidth=1.5, ms=5.7, lw=2.3)
            val = m[-1]
            label = '同じ方向' if val == 0 else f'{val:+.2f}'.replace('-', '−')
            ax.annotate(label, (4, u[-1] if val >= 0. or not h else l[-1]),
                        xytext=(-1, 7 if val >= 0. or not h else -5), textcoords='offset points',
                        va='bottom' if val >= 0. or not h else 'top', ha='center',
                        fontsize=10.1, weight='bold', color=color,
                        bbox=dict(facecolor='white', edgecolor='none', pad=.3))
        ax.legend(loc='center', ncol=2, bbox_to_anchor=(.5, 1.136), fontsize=10.5, frameon=False,
                  handletextpad=.5, columnspacing=1.2)
    fig.text(.033, .061, '実験221　16,384シード、雑音の尺度0.03。縦軸は二乗誤差の減少量（千倍）、縦線は66比較の95%同時区間。左右の目盛りは異なる。',
             color=muted, size=10.7)
    fig.savefig(target or ROOT / 'docs' / 'first_correlation.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
