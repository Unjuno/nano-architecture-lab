"""Show the finite-width readout crossover and the nonzero limiting gap to C."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (4, 16, 64, 256, 1024)


def values(source=None):
    with (source or ROOT/'value_dimension.csv').open() as handle:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def interval(beta, p, left, right):
        base = f'beta={beta}'
        finite = p != 'limit'
        label = base+(f' p={p}' if finite else '')
        l, r = (left, right) if finite else ('J_'+left, 'J_'+right)
        cell = (label if finite else base+' limit')+' lag=all'
        row = table['primary', f'{label} {l}_minus_{r}']
        mean, lo, hi = [float(row[f]) for f in ('mean', 'joint_lower', 'joint_upper')]
        if not lo <= mean <= hi or int(row['seeds']) != 8192:
            raise ValueError('invalid interval or seed count')
        diff = float(table[cell, l]['mean'])-float(table[cell, r]['mean'])
        np.testing.assert_allclose(mean, diff, atol=1e-14, rtol=0.)
        return mean, lo, hi

    y = np.array([[[interval(b, p, l, r) for p in (*WIDTHS, 'limit')] for b in ('0.5', '1.0')]
                  for l, r in [('E', 'Z'), ('Z', 'C')]])
    if (y[1] <= 0).any():
        raise ValueError('logarithmic axis requires positive gaps')
    return 1000*y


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
    fig = plt.figure(figsize=(13, 7.1))
    fig.text(.032, .914, '観測行列を使うと16次元では悪化し、64次元では改善した', size=16.8, weight='bold')
    fig.text(.032, .84, '左は方向と長さを修正する利点。右は極限でも残る最良線形予測との差。数値は平均二乗誤差の差を1,000倍したもの。', size=11.6, color=muted)
    data = values(source)
    x = np.arange(len(WIDTHS))
    for j, title in enumerate(('元の方向 E − 修正した方向 Z', '修正後 Z − 最良線形予測 C　対数目盛')):
        pos = .081+j*.471
        fig.text(pos+.195, .757, title, ha='center', size=13.2, weight='bold')
        ax = fig.add_axes([pos, .235, .395, .428])
        ax.set_xlim(-.32, 6.08)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10.4)
        ax.set_axisbelow(True)
        ax.axvspan(4.56, 6.08, color='#eff5f8', zorder=-3)
        if j:
            ax.set_yscale('log')
            ax.set_ylim(1., 640.)
            labels = [1, 3, 10, 30, 100, 300]
            ax.set_yticks(labels, [str(v) for v in labels])
            ax.minorticks_off()
        else:
            ax.set_ylim(-300., 220.)
            ax.set_yticks(np.arange(-300, 201, 100))
            ax.axhline(0, color='#819aa9', lw=1.35)
        ax.grid(axis='y', color=grid)
        ax.set_xticks([*x, 5.25], [*map(str, WIDTHS), '極限'])
        ax.set_xlabel('値の次元 p', fontsize=11.5, labelpad=11, color=ink)
        for i, (b, color, mark) in enumerate([('0.5', '#047663', 'o'), ('1', '#ab4e21', 's')]):
            m, lo, hi = data[j, i].T
            ax.errorbar(x+.08*(i-.5), m[:-1], yerr=(m[:-1]-lo[:-1], hi[:-1]-m[:-1]),
                        fmt=mark+'-', lw=2.3, ms=5.9, color=color, capsize=3.4, elinewidth=1.3,
                        label='書き込み率 '+b)
            ax.errorbar(5.25, m[-1], yerr=[[m[-1]-lo[-1]], [hi[-1]-m[-1]]],
                        fmt=mark, ms=7.6, color=color, mfc='white', mew=1.9, capsize=2.7)
            ax.annotate(f'{m[-1]:.2f}', (5.25, m[-1]), xytext=(0, 8), textcoords='offset points',
                        ha='center', color=color, size=10.5, weight='bold')
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.016), ncol=2, frameon=False, fontsize=10.6,
                  columnspacing=1.85, borderpad=.2, handlelength=1.7, handletextpad=.6)
    fig.text(.032, .082, '実験214　キーは16次元、観測雑音の尺度は0.03。指定から1、8、32、128件後での平均。左は正なら改善、右は値が小さいほど C に近い。', size=10.6, color=muted)
    fig.text(.032, .032, '8,192シード。白抜きは各キー経路の理論上の極限を平均した値。縦線は95%同時区間で、記号より短い場合がある。', size=10.6, color=muted)
    fig.savefig(target or ROOT/'docs'/'value_dimension.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
