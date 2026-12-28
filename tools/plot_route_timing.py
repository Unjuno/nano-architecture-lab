"""First-write effects and the one-read exception, from archived primary contrasts."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = (('0.5', '0.5'), ('0.5', '1.0'), ('1.0', '0.5'), ('1.0', '1.0'))


def values(source=None):
    with (source or ROOT / 'route_timing.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def contrast(name):
        record = rows['primary', name]
        return np.array([float(record[k]) for k in ('mean', 'joint_lower', 'joint_upper')])

    series = []
    for b, c in CASES:
        name = f'b={b} c={c}'
        first = contrast(f'b={b} first_F_minus_T')
        late = contrast(name+' late_F_minus_T')
        full = contrast(name+' F_minus_T')
        special = full if b == '0.5' else contrast(name+' F_minus_J')
        np.testing.assert_allclose((first[0]+3*late[0])/4, full[0], rtol=0., atol=1e-14)
        if b == '1.0':
            np.testing.assert_allclose(.75*late, special, rtol=0., atol=1e-14)
            np.testing.assert_allclose(contrast(name+' T_minus_J'),
                                       -.25*first[[0, 2, 1]], rtol=0., atol=1e-14)
        scope = name+' lag=all'
        f, t, j = [float(rows[scope, k]['mean']) for k in ('F', 'T', 'J')]
        np.testing.assert_allclose([f-t, f-j], [full[0], special[0]], rtol=0., atol=1e-14)
        series.append([full, special, first, late])
    return np.array(series)*1000


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.lines import Line2D

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, muted, grid = '#113044', '#425d70', '#dfe7eb'
    blue, green = '#365c9a', '#007c68'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark,
                         'xtick.color': muted, 'ytick.color': dark})
    data = values(source)
    fig = plt.figure(figsize=(12.1, 6.8))
    ax = fig.add_axes([.215, .274, .52, .445])
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_ylim(3.55, -.55)
    ax.set_xlim(-14, 10)
    ax.set_xticks([-12, -8, -4, 0, 4, 8])
    ax.tick_params(length=0, labelsize=11.3, pad=9)
    ax.grid(axis='x', color=grid)
    ax.set_axisbelow(True)
    ax.axvline(0., color='#859cac', lw=1.35)
    styles = [(blue, 's', 'T　最初に選んだ方向を継続'), (green, 'o', 'J　直後の完全上書きだけ F に戻す')]
    for i, ((first, later), row) in enumerate(zip(CASES, data, strict=True)):
        for x, text in ((-.29, first), (-.105, later)):
            ax.text(x, i, text, transform=ax.get_yaxis_transform(), va='center', ha='center',
                    size=12.5, weight='bold' if x < -.2 else 'normal')
        for j, (color, marker, _) in enumerate(styles):
            mean, low, high = row[j]
            y = i+.33*(j-.5)
            ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt=marker, color=color,
                        lw=0., markersize=7, capsize=4, elinewidth=2.)
            ax.text(1.129+j*.202, i, f'{mean:+.2f}'.replace('-', '−'), color=color, size=12,
                    weight='bold', ha='center', va='center', transform=ax.get_yaxis_transform())
        if i >= 2:
            ax.plot(row[:2, 0], [i-.165, i+.165], color='#b3c6d2', lw=1.7, zorder=1)
    ax.plot([-.355, 1.42], [1.5, 1.5], color=grid, transform=ax.get_yaxis_transform(), clip_on=False)
    fig.text(.032, .916, '完全上書き直後の1回だけ読み方を変えると、4時点の平均が改善した',
             size=17, weight='bold')
    fig.text(.032, .839, '書き込み係数を追う F と比較した。右ほど誤差が小さい。書き込み率が直後に0.5なら、T と J は同じ方式になる。',
             color=muted, size=11.85)
    for x, text in ((.064, '直後'), (.16, 'その後'), (.475, 'F からの平均二乗誤差の減少量（千倍）'),
                    (.802, 'F − T'), (.907, 'F − J')):
        fig.text(x, .75, text, ha='center', size=11.7, weight='bold')
    handles = [Line2D([], [], ls='', marker=m, color=c, markersize=8, label=t) for c, m, t in styles]
    fig.legend(handles=handles, ncol=2, loc='center', bbox_to_anchor=(.5, .147), frameon=False,
               fontsize=11.6, columnspacing=2.5, handletextpad=.35)
    fig.text(.032, .048, '実験213　32,768シード。横線は23比較の95%同時区間。直後は65件目、その後は66件目以降の書き込み率。',
             color=muted, size=10.8)
    fig.savefig(target or ROOT / 'docs' / 'route_timing.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
