"""Show both correlation gains on one diverging color scale for experiment 206."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = (.93, .40, 0.)
C = (-.60, -.15, 0., .60)


def gains(path=None):
    with (path or ROOT / 'transition_trace.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}
    result = np.empty((2, 3, 4, 3))
    for i, a in enumerate(A):
        for j, c in enumerate(C):
            cell = f'a={a:.2f} c={c:.2f}'
            for m, method in enumerate(('given', 'predicted')):
                contrast = rows['primary', f'{cell} write_minus_{method}']
                mean, lo, hi = (float(contrast[k]) for k in ('mean', 'joint_lower', 'joint_upper'))
                if not lo <= mean <= hi:
                    raise ValueError('invalid limits')
                reference, candidate = [float(rows[f'{cell} lag=all', k]['mean'])
                                        for k in ('write', method)]
                np.testing.assert_allclose(mean, reference-candidate, atol=1e-14, rtol=0.)
                result[m, i, j] = mean, lo, hi
    return result


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, slate = '#102e42', '#425d70'
    teal, rust = '#00685f', '#a23812'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark,
                         'xtick.color': slate, 'ytick.color': slate})
    cmap = LinearSegmentedColormap.from_list('gain', [rust, '#f5f6f8', teal])
    table = gains(source)
    size = np.abs(table[..., 0]).max()
    fig = plt.figure(figsize=(12.9, 5.85))
    fig.text(.04, .902, '指定直後のキー同士・値同士の内積と読み出し誤差',
             fontsize=18, weight='bold')
    fig.text(.04, .825, '相関を使わない方式の平均二乗誤差から、各方式の平均二乗誤差を引いた値。正なら改善、負なら悪化。',
             fontsize=11.8, color=slate)
    for x, title, matrix in zip((.091, .563), ('真の隣接内積を使う場合（F − H）',
                                                   '予測で代用する場合（F − R）'), table, strict=True):
        ax = fig.add_axes([x, .265, .397, .377])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both', length=0, labelsize=11, pad=8)
        ax.set_xticks(range(4), ['−0.60', '−0.15', '0', '+0.60'])
        ax.set_yticks(range(3), ['0.93', '0.40', '0'])
        ax.set_yticks(np.arange(-.5, 3), minor=True)
        ax.set_xticks(np.arange(-.5, 4), minor=True)
        ax.tick_params(which='minor', length=0)
        ax.grid(which='minor', color='white', lw=2.5)
        ax.set_xlabel('値の内積', fontsize=11, labelpad=9)
        ax.set_ylabel('キーの内積', fontsize=11, labelpad=10)
        ax.xaxis.tick_top()
        ax.imshow(matrix[..., 0], vmin=-size, vmax=size, cmap=cmap, aspect='auto')
        fig.text(x+.1985, .737, title, ha='center', fontsize=13, weight='bold')
        for i, j in np.ndindex(3, 4):
            value, lower, upper = matrix[i, j]
            color = 'white' if abs(value) > .55*size else dark
            mark = ' †' if lower <= 0 <= upper else ''
            ax.text(j, i, f'{value:+.4f}{mark}'.replace('-', '−'), fontsize=12.7, color=color,
                    weight='bold', ha='center', va='center')
    crosses = (table[..., 1] <= 0) & (table[..., 2] >= 0)
    note = ('† は95%同時区間がゼロを含む比較。' if crosses.any()
            else '図の24比較はすべて95%同時区間がゼロを含まなかった。')
    fig.text(.04, .105, note+'左右で色の尺度は共通。', fontsize=11, color=slate)
    fig.text(.04, .042, '実験206　16,384シード。64件目を指定し、65件目の生成条件だけを変更。1、8、32、128件後を等しく平均。',
             fontsize=10.8, color=slate)
    fig.savefig(target or ROOT / 'docs' / 'transition_trace.png', dpi=135, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
