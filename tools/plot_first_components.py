"""Show the two terms of the initial direction and the effect of keeping F for longer."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATES = ('0.50', '0.75', '0.90', '0.99', '1.00')


def values(source=None):
    with (source or ROOT / 'first_components.csv').open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def effect(metric, reverse=False):
        row = rows['primary', metric]
        result = np.array([float(row[k]) for k in ('mean', 'joint_lower', 'joint_upper')])
        if not result[1] <= result[0] <= result[2]:
            raise ValueError('invalid confidence interval')
        return -result[[0, 2, 1]] if reverse else result

    split = []
    for rate in RATES:
        b = 'b='+rate
        f, h, n, t = [float(rows[b+' lag=1', k]['mean']) for k in 'FHNT']
        earlier, later = [effect(b+' '+k) for k in ('prior', 'latest')]
        np.testing.assert_allclose([earlier[0], later[0], earlier[0]+later[0]],
                                   [(f-h+n-t)/2, (f-n+h-t)/2, f-t], rtol=0., atol=1.e-14)
        split.append([earlier, later])
    duration = []
    for c in ('0.5', '1.0'):
        name = 'b=1.00 c='+c
        initial = float(rows[name+' average', 'J1']['mean'])
        series = [np.zeros(3)]
        for end in range(2, 9):
            rule = float(rows[name+' average', f'J{end}']['mean'])
            change = effect(name+f' J{end}_minus_J1', reverse=True)
            np.testing.assert_allclose(initial-rule, change[0], rtol=0., atol=1.e-14)
            series.append(change)
        duration.append(series)
    return np.array(split).swapaxes(0, 1)*1000, np.array(duration)*1000


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dfe7eb'
    teal, red, blue, gold = '#007864', '#b2402c', '#315ca5', '#a45310'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': muted, 'axes.labelcolor': ink})
    fig = plt.figure(figsize=(12.8, 7.1))
    fig.text(.035, .91, '完全上書きが続くと、読み方を変える利点は最初の1件より長く続いた',
             size=17, weight='bold')
    fig.text(.035, .838, '左は最初の1件後の誤差を分解した。右は書き込み係数 F で読む期間を延ばし、1〜8件後の平均で比較した。',
             color=muted, size=11.7)
    split, duration = values(source)
    left, right = [fig.add_axes([x, .24, .398, .387]) for x in (.086, .563)]
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=grid)
        ax.axhline(0., color='#8da2b0', lw=1.25)
        ax.tick_params(length=0, labelsize=11, pad=7)
    fig.text(.035, .746, '直後に T を使った改善幅の内訳', weight='bold', size=13.5)
    fig.text(.524, .746, '直後だけ F で読む場合からの改善幅', weight='bold', size=13.5)
    left.set_ylim(-84, 22)
    left.set_yticks([-80, -60, -40, -20, 0, 20])
    left.set_xticks(np.arange(5), RATES)
    left.set_xlim(-.52, 4.49)
    left.set_xlabel('指定直後の書き込み率 b', labelpad=11, fontsize=11.4)
    for j, (color, label) in enumerate(((teal, '指定前の寄与 W'), (red, '直後の寄与 U'))):
        mean, low, high = split[j].T
        x = np.arange(5)+.17*(2*j-1)
        left.bar(x, mean, width=.296, color=color, label=label)
        left.errorbar(x, mean, yerr=(mean-low, high-mean), color=ink, fmt='none',
                      capsize=3.8, elinewidth=1.4)
        for i, y in enumerate(mean):
            offset = 5 if y > 0 else -6
            left.annotate(f'{y:+.1f}'.replace('-', '−'), (x[i], high[i] if y > 0 else low[i]),
                          xytext=(0, offset), textcoords='offset points', ha='center',
                          va='bottom' if y > 0 else 'top', color=color, size=9.4, weight='bold')
    right.set_xlim(.75, 8.35)
    right.set_ylim(-5, 19)
    right.set_yticks([-4, 0, 4, 8, 12, 16])
    right.set_xticks(range(1, 9))
    right.set_xlabel('指定後、何件目まで F で読むか', labelpad=11, fontsize=11.4)
    for j, (color, marker, label) in enumerate(((gold, 's', '後続の率 0.5'), (blue, 'o', '後続の率 1.0'))):
        y, lo, hi = duration[j].T
        right.errorbar(range(1, 9), y, yerr=(y-lo, hi-y), fmt=marker+'-', ms=5.5, lw=2.2,
                       color=color, capsize=3, label=label)
    right.annotate(f'5件まで　{duration[1, 4, 0]:+.2f}', (5, duration[1, 4, 0]), xytext=(1.5, 16.2), size=10.8,
                   weight='bold', color=blue, arrowprops=dict(arrowstyle='-', lw=1., color=blue))
    right.text(4.2, -4.12, '2件以上続けると悪化', size=10.3, color=gold, ha='center')
    for ax in (left, right):
        ax.legend(loc='center', bbox_to_anchor=(.5, 1.166), ncol=2, frameon=False,
                  fontsize=10.65, columnspacing=1.0, handletextpad=.45)
    fig.text(.035, .05, '実験218　16,384シード。縦軸は二乗誤差の減少分（千倍）。縦線は58比較の95%同時区間。右は指定直後の書き込み率が1。',
             color=muted, size=10.6)
    fig.savefig(target or ROOT / 'docs' / 'first_components.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
