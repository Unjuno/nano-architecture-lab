"""Plot changes in average retrieval loss as the time distribution of queries changes."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
CENTERS = (.652, .713, .793, .789)
SHARES = np.array([63/190, 378/505, .9])


def losses(data, w):
    return data[..., 0, None]+data[..., 1, None]*w+data[..., 2, None]*(1.-w)


def crossing(data):
    n, b, c = np.moveaxis(data[..., 0, :]-data[..., 1, :], -1, 0)
    if np.any(c <= b):
        raise ValueError('expected a decreasing difference')
    return (n+c)/(c-b)


def values(source=None):
    with (source or ROOT/'prefix_weight.csv').open() as f:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(f)}
    data = np.empty((4, 4, 3))
    for i, tag in enumerate(CASES):
        for j, mode in enumerate('HTPF'):
            line = tag+' lag=128 '+mode
            data[i, j] = [float(rows[line, s]['mean']) for s in ('new', 'prefix', 'later')]
            expected = [float(rows[line, s]['mean']) for s in ('uniform', 'matched', 'early')]
            np.testing.assert_allclose(losses(data[i, j], SHARES), expected, rtol=0., atol=1.e-12)
    return data


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.lines import Line2D

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    colors = ('#007565', '#bb4619')
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    data = values(source)
    fig = plt.figure(figsize=(13.6, 9.4))
    fig.text(.041, .937, 'いつの記憶を読むかで、書き込み時に重く数えたいキーが変わる',
             weight='bold', size=17)
    fig.text(.041, .883, '128件後の平均誤差の差　　小さいほうの誤差 min(H, T) から P または F を引いた値。ゼロより上なら H と T の両方に勝る。',
             size=11.9, color=muted)
    fig.legend([Line2D([], [], color=c, lw=2.7, marker=m, markersize=6, linestyle=s)
                for c, s, m in zip(colors, ('-', '--'), ('o', 's'), strict=True)],
               ['P　指定前のキーを6倍で集計', 'F　指定前の割合を約75%に固定'],
               loc='center left', bbox_to_anchor=(.032, .827), ncol=2, frameon=False, fontsize=11.6)
    fig.text(.963, .82, '網掛けは H と T の順位が逆転すると予測した範囲', size=10.7,
             color=muted, ha='right')
    for i, (panel, root, center) in enumerate(zip(data, crossing(data), CENTERS, strict=True)):
        ax = fig.add_axes([.08+.488*(i % 2), .509-.347*(i//2), .386, .222])
        ax.set_title(f'キー内積 {(.93, .99)[i//2]:.2f}　 値内積 {("−0.6", "+0.6")[i%2]}',
                     size=11.7, loc='left', pad=10., weight='bold')
        ax.set_title(f'標本での逆転 {100*root:.1f}%', loc='right', size=10.9, color=muted, pad=10.)
        ax.set_xlim(29., 101.)
        ax.set_ylim(-.087, .074)
        ax.set_yticks([-.08, -.04, 0, .04])
        ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
        ax.tick_params(length=0., labelsize=10.1, pad=6.)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color=grid)
        ax.axvspan(100*(center-.03), 100*(center+.03), color='#e8eff3')
        ax.axhline(0., color='#628197', lw=1.25)
        x = np.unique(np.r_[np.arange(.3, 1.001, .005), root, SHARES])
        for j, (color, line, shape) in enumerate(zip(colors, ('-', '--'), ('o', 's'), strict=True)):
            for mode, w in enumerate((x, SHARES)):
                h, t, p, f = losses(panel, w)
                y = np.minimum(h, t)-(p, f)[j]
                if np.any((y <= -.087) | (y >= .074)):
                    raise ValueError('point outside plot')
                if mode:
                    ax.scatter(100*w, y, color=color, marker=shape, edgecolor='white',
                               linewidth=.9, s=57., zorder=3)
                else:
                    ax.plot(100*w, y, color=color, linestyle=line, lw=2.45)
    fig.text(.514, .08, '過去への問い合わせのうち指定前の63件が占める割合 w（%）',
             size=12., ha='center', weight='bold')
    fig.text(.041, .023, '点は事前に決めた3つの比率（33.2%、74.9%、90%）。線は4,096シードの平均から計算した。区間と判定は本文を参照。',
             color=muted, size=10.9)
    fig.savefig(target or ROOT/'docs'/'prefix_weight.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
