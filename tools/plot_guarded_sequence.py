"""Four different errors after 128 protected writes with fixed and updated history."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(a, r) for a in ('0.93', '0.99') for r in ('-0.6', '+0.6')]
FIELDS = ('joint', 'old', 'prefix', 'new')


def values(source=None):
    with (source or ROOT/'guarded_sequence.csv').open() as f:
        rows = {(x['scope'], x['metric']): x for x in csv.DictReader(f)}

    def value(field, a, r):
        tag = f'a={a} r={r} lag=128'
        row = rows['primary', f'{tag} {field} H_minus_T']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        left, right = [float(rows[tag+' '+k, field]['mean']) for k in ('H', 'T')]
        if not lo <= mean <= hi or int(row['seeds']) != 4096:
            raise ValueError('invalid seed count or interval')
        np.testing.assert_allclose(mean, left-right, rtol=0., atol=1.e-12)
        return mean, lo, hi

    return np.array([[value(field, *cell) for cell in CELLS] for field in FIELDS])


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
    values_by_field = values(source)
    fig, axes = plt.subplots(2, 2, figsize=(13., 8.1))
    fig.subplots_adjust(left=.137, right=.91, top=.751, bottom=.201, hspace=.71, wspace=.62)
    fig.text(.036, .921, '過去全体では改善しても、最初の63件は読み出しにくくなる', weight='bold', size=17)
    fig.text(.036, .857, '指定から128件後の二乗誤差。指定時に集計を止める H から、集計を続ける T を引いた。正なら T の誤差が小さい。',
             color=muted, size=11.8)
    names = ('新しい1件と過去平均の和', '過去190件の平均', 'うち指定前の63件の平均', '新しい1件')
    for ax, title, rows in zip(axes.flat, names, values_by_field, strict=True):
        ax.set_title(title, pad=11., weight='bold', fontsize=12.4)
        ax.set_xlim(-.155, .29)
        ax.set_ylim(3.5, -.5)
        ax.set_yticks(range(4), [f'{a}    {r}'.replace('-', '−') for a, r in CELLS])
        ax.set_xticks([-.1, 0., .1, .2])
        ax.tick_params(length=0, labelsize=10.4, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color=grid)
        ax.axvline(0, color='#819aa9', lw=1.3)
        ax.axhline(1.5, color=grid, lw=1.2)
        ax.text(-.15, 1.08, 'キー　 値', color=muted, ha='center', transform=ax.transAxes, size=10.3)
        for j, (mean, lo, hi) in enumerate(rows):
            if not -.155 < lo <= mean <= hi < .29:
                raise ValueError('out of range interval')
            color = '#007664' if lo > 0 else '#a34422' if hi < 0 else '#617585'
            ax.barh(j, mean, height=.42, color=color, alpha=.19)
            ax.errorbar(mean, j, xerr=[[mean-lo], [hi-mean]], fmt='o', color=color,
                        capsize=4., elinewidth=1.8, ms=5.)
            ax.text(1.04, j, f'{mean:+.4f}'.replace('-', '−'), va='center', color=color,
                    transform=ax.get_yaxis_transform(), size=10.6, weight='bold')
    fig.text(.036, .101, '行の数値は指定後の隣接キーと隣接値の内積。過去190件は指定前63件と指定後127件で、指定した1件と新しい1件を含まない。',
             color=muted, size=10.8)
    fig.text(.036, .048, '実験232　4,096シードの平均と95%同時区間。いずれも指定値は保持率で補正すると復元できた。',
             color=muted, size=10.8)
    fig.savefig(target or ROOT/'docs'/'guarded_sequence.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
