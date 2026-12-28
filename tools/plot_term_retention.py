"""Separate the initial term retained for later from the current term used for output."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def values(source=None):
    with (source or ROOT / 'term_retention.csv').open() as handle:
        data = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def effect(label, metric, sign=1):
        row = data['primary', label+' '+metric]
        mean, low, high = [float(row[x]) for x in ('mean', 'joint_lower', 'joint_upper')]
        if not low <= mean <= high or int(row['seeds']) != 32768:
            raise ValueError('invalid interval')
        l, r = metric.split('_minus_')
        scope = 'c=0.5 lag=1' if label == 'first' else label
        diff = float(data[scope, l]['mean'])-float(data[scope, r]['mean'])
        np.testing.assert_allclose(diff, mean, atol=1.e-14, rtol=0.)
        return (mean, low, high) if sign > 0 else (-mean, -high, -low)

    rows = [effect('first', 'H_minus_T')]
    groups = [f'c={c} {part}' for c in ('0.5', '1.0') for part in ('middle', 'late')]
    retained = [effect(name, 'K_minus_T') for name in groups]
    current = [effect(name, 'T_minus_O', -1) for name in groups]
    return 1000*np.array([rows+retained, rows+current])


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
    data = values(source)
    fig = plt.figure(figsize=(12.8, 6.75))
    fig.text(.033, .91, '直後には誤差を増やした項が、後の読み出しでは役に立った', size=16.9, weight='bold')
    fig.text(.033, .834, '各項を加えると指定値の復元誤差がどれだけ減るか。正は改善、負は悪化。最初の1件後では2列とも同じ項を表す。',
             color=muted, size=11.7)
    labels = [('共通', '1件後'), ('0.5', '2〜7件後'), ('0.5', '8、32、128件後'),
              ('1.0', '2〜7件後'), ('1.0', '8、32、128件後')]
    for x, label in ((.071, '後続の率'), (.191, '読み出す時点'), (.461, '最初の項を残す効果'),
                     (.808, 'その時点の最新の項を加える効果')):
        fig.text(x, .731, label, size=11.7, weight='bold', ha='center')
    for j, series in enumerate(data):
        ax = fig.add_axes([.313+j*.347, .224, .296, .458])
        ax.set_xlim(-80, 16)
        ax.set_xticks([-80, -60, -40, -20, 0, 10])
        ax.set_ylim(4.55, -.55)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10.5, pad=8)
        ax.patch.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=grid)
        ax.axvline(0., color='#819aa9', lw=1.3)
        if not j:
            for y in (.5, 2.5):
                ax.plot([-.95, 2.18], [y, y], color=grid, lw=1.2, clip_on=False,
                        transform=ax.get_yaxis_transform())
        for i, ((mean, lo, hi), (rate, lag)) in enumerate(zip(series, labels, strict=True)):
            if not j:
                for x, label in ((-.818, rate), (-.412, lag)):
                    ax.text(x, i, label, size=11.6, weight='bold' if label == rate else 'normal',
                            va='center', ha='center', transform=ax.get_yaxis_transform())
            color = '#007b69' if lo > 0 else '#b4462e' if hi < 0 else '#657b89'
            ax.hlines(i, 0., mean, color=color, alpha=.20, lw=7.5)
            ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], color=color, fmt='o',
                        elinewidth=1.6, capsize=4, ms=6.4)
            txt = f'{mean:+.2f}'.replace('-', '−') if abs(mean) >= .01 else '約0'
            right = mean < -32
            ax.annotate(txt, (hi if right else lo, i), xytext=(8 if right else -8, 0),
                        textcoords='offset points', ha='left' if right else 'right', va='center',
                        weight='bold', color=color, fontsize=11,
                        bbox=dict(facecolor='white', edgecolor='none', pad=.4))
    fig.text(.033, .106, '左は最初の項だけを除いた場合との差（K − T）、右は最新の項をその時点の出力だけから除いた場合との差（O − T）。',
             color=muted, size=10.65)
    fig.text(.033, .05, '実験220　32,768シード。指定直後は完全上書き。横軸は二乗誤差の減少量（千倍）、横線は56比較の95%同時区間。',
             color=muted, size=10.65)
    fig.savefig(target or ROOT / 'docs' / 'term_retention.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
