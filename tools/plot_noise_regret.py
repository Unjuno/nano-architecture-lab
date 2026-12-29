"""Read-calibration comparisons with explicit small effects and simultaneous intervals."""
import csv
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6')))
LEVELS = ('0.10', '0.30', '0.60', '1.00', '2.00')
FIELDS = ('S_minus_N', 'S_minus_H', 'T_minus_N', 'T_minus_H')


def values(source=None):
    with (source or ROOT/'noise_regret.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    return np.array([[[[1000.*float(rows[f'a={a} r={r} sigma={s} {name}'][f])
                        for f in ('mean', 'joint_lower', 'joint_upper')]
                       for a, r in CASES] for s in LEVELS] for name in FIELDS])


def number(x, sign=False):
    digits = 2 if abs(x) >= 100 else 3 if abs(x) >= .1 else 5
    fmt = ('+' if sign else '')+('.1e' if 0. < abs(x) < 1.e-5 else f'.{digits}f')
    return format(x, fmt).replace('-', '−')


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.patches import Rectangle

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted = '#103145', '#405e71'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink})
    fig = plt.figure(figsize=(15., 11.))
    fig.text(.031, .942, '観測する量を増やすと、雑音の強さを知る方法を上回れるか', weight='bold', size=18.)
    fig.text(.031, .894, '真の分散で順に決めた誤差から、推定分散で書き込みとゲートを同時に決めた誤差を引く。上段は書き込み、下段はゲートを先に決める。', size=12., color=muted)
    titles = ('S − N　書き込みを先に決定 ／ 1行で推定', 'S − H　書き込みを先に決定 ／ 16行で推定',
              'T − N　ゲートを先に決定 ／ 1行で推定', 'T − H　ゲートを先に決定 ／ 16行で推定')
    for index, matrix in enumerate(values(source)):
        x0 = .03+.488*(index % 2)
        y0 = .808-.385*(index//2)
        fig.text(x0, y0+.024, titles[index], weight='bold', size=13.2)
        fig.text(x0+.021, y0-.015, 'σ', size=12., ha='center', weight='bold', color=muted)
        for i, (a, r) in enumerate(CASES):
            x = x0+.044+.102*i
            fig.text(x+.051, y0-.015, a+' / '+r.replace('-', '−'), size=11., ha='center', color=muted)
            for j, (mean, lo, hi) in enumerate(matrix[:, i]):
                y = y0-.024-.056*j
                if lo > 1.e-6:
                    color, shade = '#006655', '#e2f4ed'
                elif hi < -1.e-6:
                    color, shade = '#993c18', '#fbeae1'
                else:
                    color, shade = '#425f71', '#edf1f4'
                if not i:
                    fig.text(x0+.021, y-.027, LEVELS[j], size=11.5, ha='center', va='center',
                             color=ink, weight='bold')
                patch = Rectangle((x+.001, y-.054), .1, .053, transform=fig.transFigure,
                                  facecolor=shade, edgecolor='none', zorder=-5)
                fig.add_artist(patch)
                fig.text(x+.051, y-.020, number(mean, True), ha='center', va='center',
                         size=12.5, color=color, weight='bold')
                fig.text(x+.051, y-.040, f'[{number(lo)}, {number(hi)}]', size=8.7,
                         color=color, ha='center', va='center')
    fig.text(.03, .070, '緑は推定して同時に選ぶほうが低誤差、茶は順に決めるほうが低誤差、灰色は符号が未確定。平均差と95%同時区間を1,000倍で表示。', size=11., color=muted)
    fig.text(.03, .029, '列は指定後の隣接内積（キー / 値）、行は雑音の尺度。1行と16行はそれぞれ32、512成分を別に観測。4,096シード。', size=11., color=muted)
    fig.savefig(target or ROOT/'docs'/'noise_regret.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
