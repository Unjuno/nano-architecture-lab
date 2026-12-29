"""Plot all 110 coefficients, marking the four near-identical pairs explicitly."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (.03, .30)
RATES = (.5, .75, .90, .99, 1.)
TIMES = ('1', '2', '3', '4', '5', '6', '7', '8', '32', '128', 'all')


def values(source=None):
    with (source or ROOT/'blend_reference.csv').open() as stream:
        records = list(csv.DictReader(stream))
    keys = [(float(r['sigma']), float(r['beta']), r['lag']) for r in records]
    if keys != [(s, b, t) for s in LEVELS for b in RATES for t in TIMES]:
        raise ValueError('missing, repeated or reordered calibration entry')
    w, d, r, count = np.array([[float(row[f]) for f in ('weight', 'mean_d', 'mean_r', 'draws')]
                               for row in records]).T.reshape(4, 2, 5, 11)
    if not (count > 0.).all() or not (d >= 0.).all():
        raise ValueError('invalid training observation counts or distance')
    np.testing.assert_array_equal(count[:, :, :-1].sum(1), 8192)
    np.testing.assert_array_equal(count[:, :, :-1].sum(2), count[:, :, -1])
    close = d <= 1.e-12
    w0 = np.divide(r, d, where=~close, out=np.full_like(w, .5))
    np.testing.assert_allclose(w, w0.clip(0., 1.), atol=1e-13, rtol=0.)
    return w, close


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted = '#103145', '#405e71'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink})
    w, close = values(source)
    palette = LinearSegmentedColormap.from_list('weight', ['#f3f5f5', '#a8ded5', '#077764', '#054342'])
    fig = plt.figure(figsize=(13.6, 8.25))
    fig.text(.043, .922, '直交化した出力を何割混ぜるか', size=18., weight='bold')
    fig.text(.043, .86, '0 なら元の出力のみ、1 なら直交化した出力のみ。右端は時点をまとめて訓練した別の重み。',
             size=12., color=muted)
    ax = fig.add_axes([.036, .171, .927, .656])
    ax.set_xlim(-2.35, 11.4)
    ax.set_ylim(10.53, -1.55)
    ax.axis('off')
    for x, text in [(-1.82, '雑音'), (-.63, '率'), (4.97, '指定後の書き込み件数で選ぶ H'), (10.75, '共通 G')]:
        ax.text(x, -1.16, text, size=11., weight='bold', ha='center', va='center')
    for j, t in enumerate(TIMES[:-1]):
        ax.text(j+.5, -.43, t, size=11., color=muted, ha='center', va='center')
    for i, level in enumerate(LEVELS):
        start = i*5.46
        ax.text(-1.82, start+2.5, f'{level:.2f}', va='center', ha='center', weight='bold', size=12.5)
        for j, rate in enumerate(RATES):
            y = start+j
            ax.text(-.63, y+.5, f'{rate:.2f}', va='center', ha='center', size=11.8)
            for k, weight in enumerate(w[i, j]):
                x = k+.25*(k == 10)
                missing = close[i, j, k]
                face = '#fff2d5' if missing else palette(weight)
                ax.add_patch(plt.Rectangle((x, y), .98, .954, facecolor=face, edgecolor='none'))
                label = '0.50*' if missing else f'{weight:.2f}'
                color = '#824e0d' if missing else 'white' if weight > .53 else ink
                ax.text(x+.49, y+.48, label, ha='center', va='center', color=color,
                        weight='bold' if weight in (0., 1.) else 'normal', size=11.6)
    fig.text(.043, .103, '＊ 2出力の二乗距離の平均が 10⁻¹² 以下。丸め誤差による振れを避けるため、半分ずつ混ぜた。', color=muted, size=11.1)
    fig.text(.043, .046, '実験230　5段階の書き込み率を使う訓練4,096シード。数値は小数第2位まで。評価用の8,192シードは重みの推定には使っていない。',
             color=muted, size=10.9)
    fig.savefig(target or ROOT/'docs'/'blend_reference.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
