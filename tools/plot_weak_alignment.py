"""Contrast three alignment rates with the distinct E and Z limits in experiment 223."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (4, 16, 64, 256, 1024, 4096)


def values(directory=ROOT):
    with (directory/'weak_alignment.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}
    with (directory/'weak_alignment_limits.csv').open() as handle:
        theory = {r['path']: r for r in csv.DictReader(handle)}
    mse = [[float(rows[f'{path} p={p}', 'M_K']['mean']) for p in WIDTHS]
           + [float(theory[path]['M_K'])] for path in ('zero', 'one', 'three', 'slow')]
    effect = []
    for key in ('Z', 'E'):
        series = []
        for p in WIDTHS:
            label = f'slow p={p}'
            row = rows['primary', f'{label} {key}_R_minus_K']
            mean, lo, hi = (float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper'))
            if not lo <= mean <= hi or int(row['seeds']) != 8192:
                raise ValueError('invalid joint interval')
            expected = [float(rows[label, key+'_'+suffix]['mean']) for suffix in ('R', 'K')]
            np.testing.assert_allclose(mean, expected[0]-expected[1], rtol=0., atol=1e-14)
            series.append([mean, lo, hi])
        limit = float(theory['slow'][key+'_R'])-float(theory['slow'][key+'_K'])
        effect.append([*series, [limit]*3])
    return np.array(mse), np.array(effect)


def plot(directory=ROOT, target=ROOT/'docs'/'weak_alignment.png'):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': muted})
    data, effect = values(directory)
    fig = plt.figure(figsize=(13., 7.25))
    fig.text(.032, .91, '直交に近づく速さと読み出し方で、相関を補正する効果が変わる', size=17, weight='bold')
    fig.text(.032, .84, '左の4経路では、予測と直前の値のコサインがどれもゼロに近づく。右は、左で推定誤差がゼロに近づく経路。', size=11.6, color=muted)
    x = np.arange(6)
    colors = ('#586979', '#6549a0', '#a54b22', '#067568')
    for j, title in enumerate(('補正後の内積の推定誤差', '補正による読み出し誤差の減少量')):
        pos = .070+j*.482
        fig.text(pos+.205, .753, title, ha='center', weight='bold', size=13.3)
        ax = fig.add_axes([pos, .236, .407, .429])
        ax.spines[:].set_visible(False)
        ax.set_xlim(-.24, 7.15)
        ax.set_ylim(*([-.024, .407] if j == 0 else [-.148, .453]))
        ax.set_yticks(np.arange(0., .4001, .05) if j == 0 else np.arange(-.1, .41, .1))
        ax.tick_params(length=0, labelsize=10.5, pad=6)
        ax.set_xticks([*x, 6.24], [*map(str, WIDTHS), '極限'])
        ax.set_xlabel('値の次元 p', fontsize=11.5, color=ink, labelpad=10)
        ax.set_axisbelow(True)
        ax.axvspan(5.6, 7.15, color='#f0f5f7', zorder=-2)
        ax.grid(axis='y', color=grid)
        ax.axhline(0., color='#819aa9', lw=1.2)
        if not j:
            for y, color, marker, label in zip(data, colors, ('o', 's', '^', 'D'),
                                                ('λ = 0', 'λ = 1', 'λ = 3', 'λ が増加'), strict=True):
                ax.plot(x, y[:-1], marker=marker, ms=5.9, color=color, lw=2.3, label=label)
                ax.plot(6.24, y[-1], marker=marker, ms=7.4, mfc='white', color=color, mew=1.8)
                ax.text(6.24, y[-1]+.018, f'{y[-1]:.3f}', ha='center', color=color, weight='bold', size=10.3)
        else:
            for y, color, marker, label in zip(effect, colors[::-1][:2], ('D', 's'),
                                                ('Z　観測行列で方向も修正', 'E　補助方向を使う'), strict=True):
                m, lo, hi = y[:-1].T
                ax.errorbar(x, m, yerr=(m-lo, hi-m), fmt=marker+'-', ms=5.7, capsize=3.5,
                            color=color, lw=2.2, elinewidth=1.5, label=label)
                val = y[-1, 0]
                ax.plot(6.24, val, marker=marker, ms=7.4, mfc='white', color=color, mew=1.8)
                ax.text(6.24, val+.024, f'{val:+.3f}'.replace('-', '−'), ha='center',
                        color=color, weight='bold', size=10.3)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.012), ncol=2 if j else 4, fontsize=10.,
                  frameon=False, handlelength=1.6, handletextpad=.5, columnspacing=1.2, borderpad=.15)
    fig.text(.032, .078, 'λ は予測が直前の値を向く強さを、他の成分のばらつきに合わせて換算した量。増加する経路では λ = (p − 1) の4乗根。', size=10.65, color=muted)
    fig.text(.032, .031, '実験223　3件の書き込み、観測雑音なし、8,192シード。右の95%同時区間はほぼ記号内。白抜きの点は理論上の極限。', size=10.65, color=muted)
    fig.savefig(target, dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
