"""Compare L minus G on the correlation and two distinct retrieval objectives."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELLS = [(b, str(p)) for b in ('0.5', '1.0') for p in (4, 16, 64, 256)]


def values(source=None):
    with (source or ROOT/'probe_compare.csv').open() as handle:
        table = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def one(b, p, mode):
        name = f'beta={b} p={p}'
        scope = name+(' writes' if mode == 'M' else ' lag=all')
        row = table['primary', name+f' {mode}_L_minus_G']
        mean, lo, hi = [float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')]
        left, right = [float(table[scope, mode+'_'+k]['mean']) for k in 'LG']
        if not lo <= mean <= hi or int(row['seeds']) != 8192:
            raise ValueError('invalid interval or seed count')
        np.testing.assert_allclose(mean, left-right, rtol=0., atol=1.e-13)
        return mean, lo, hi

    return 1000.*np.array([[one(b, p, mode) for b, p in CELLS] for mode in 'MEZ'])


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    fig = plt.figure(figsize=(13.6, 7.4))
    fig.text(.032, .92, '残差を使うと内積推定は改善するが、完全上書きが続くと読み出しは悪化する',
             weight='bold', size=16.5)
    fig.text(.032, .855, '平均二乗誤差の差（L − G）× 1,000。緑の正の値は残差を加えた G が優位。茶色は L が優位。灰色は未確定。',
             color=muted, size=11.6)
    for left, h in [(.07, '書き込み率'), (.16, '値次元')]:
        fig.text(left, .765, h, ha='center', weight='bold', size=11.2)
    panels = [('内積の推定 M', (.034, 47.), [.05, .2, 1., 5., 25.]),
              ('出力の長さを変える E', (-3.85, 2.2), [-3., -2., -1., 0., 1., 2.]),
              ('方向も変える Z', (-1.4, 4.35), [-1., 0., 1., 2., 3., 4.])]
    for j, (entries, (title, limits, ticks)) in enumerate(zip(values(source), panels, strict=True)):
        start = .211+j*.26
        fig.text(start+.111, .765, title, size=12.6, weight='bold', ha='center')
        ax = fig.add_axes([start, .227, .181, .514])
        ax.set_ylim(7.5, -.5)
        ax.patch.set_visible(False)
        ax.spines[:].set_visible(False)
        if not j:
            ax.set_xscale('log')
            ax.minorticks_off()
            ax.plot([-1., 4.22], [3.5, 3.5], color='#b5c6d0', lw=1.2,
                    transform=ax.get_yaxis_transform(), clip_on=False)
        else:
            ax.axvline(0, color='#819aa9', lw=1.3)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks, [f'{t:g}'.replace('-', '−') for t in ticks])
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=10., pad=7)
        ax.grid(axis='x', color=grid)
        for i, (mean, lo, hi) in enumerate(entries):
            if not limits[0] < lo <= mean <= hi < limits[1]:
                raise ValueError('contrast outside axis')
            if not j:
                for left, text in zip((.07, .16), CELLS[i], strict=True):
                    fig.text(left, .741-(i+.5)*.514/8, text, ha='center', va='center',
                             weight='bold' if left == .07 else 'normal', size=11.1)
            color = '#007664' if lo > 0 else '#a34422' if hi < 0 else '#617585'
            ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o', capsize=3.5,
                        ms=6.4, elinewidth=1.6, color=color)
            ax.text(1.24, i, f'{mean:+.3f}'.replace('-', '−'), weight='bold', color=color,
                    size=10.3, ha='center', va='center', transform=ax.get_yaxis_transform())
    fig.text(.032, .112, '左だけ対数目盛。内積は隣接する191組、読み出しは指定から1、8、32、128件後の平均。横線は95%同時区間。',
             size=10.8, color=muted)
    fig.text(.032, .053, '実験225　8,192シード。L は直前のキーで読む。G はその射影で残った成分を使い、もう1方向を加える。',
             size=10.6, color=muted)
    fig.savefig(target or ROOT/'docs'/'probe_compare.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
