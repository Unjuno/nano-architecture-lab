"""Draw three aligned panels from eight paired conditions."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ('base', 'decay', 'write', 'both')
RATES = (('0.995', '0.5'), ('0.980', '0.5'), ('0.995', '1'), ('0.980', '1'))
LABELS = [(sigma, *gates) for sigma in ('0.03', '0.30') for gates in RATES]
CELLS = [f'{case} sigma={sigma}' for sigma in ('0.03', '0.30') for case in CASES]


def values(source, contrasts):
    with source.open() as handle:
        rows = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def extract(cell, metric, sign):
        row = rows['primary', cell+' '+metric]
        low, mean, high = (float(row[k]) for k in ('joint_lower', 'mean', 'joint_upper'))
        if not low <= mean <= high or int(row['seeds']) != 16384 or sign not in (-1, 1):
            raise ValueError('unexpected interval, sample size or sign')
        scope = cell+' lag=all'

        def loss(k):
            return float(rows[scope, k]['mean'])

        if metric in ('numerator', 'denominator'):
            e, a, r, x = map(loss, 'EARX')
            expected = (a-e+x-r)/2 if metric == 'numerator' else (r-e+x-a)/2
        else:
            left, right = metric.split('_minus_')
            expected = loss(left)-loss(right)
        np.testing.assert_allclose(mean, expected, rtol=0., atol=1e-14)
        if sign < 0:
            return -mean, -high, -low
        return mean, low, high

    return 1000*np.array([[extract(c, *pair) for c in CELLS] for pair in contrasts])


def render(data, *, panels, title, subtitle, caption, target, labels=LABELS,
           headings=('雑音', '保持率', '書込率')):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    fig = plt.figure(figsize=(12.8, 7.1))
    fig.text(.031, .91, title, weight='bold', size=16.5)
    fig.text(.031, .84, subtitle, size=11.8, color=muted)
    coordinates = {2: ((.075, .153), (-.6027, -.2545)),
                   3: ((.053, .112, .167), (-.70, -.4375, -.192))}
    heading_x, text_x = coordinates[len(headings)]
    for x, label in zip(heading_x, headings, strict=True):
        fig.text(x, .748, label, ha='center', weight='bold', size=11)
    for j, ((header, limits, ticks), rows) in enumerate(zip(panels, data, strict=True)):
        x = .21+.266*j
        fig.text(x+.11, .748, header, ha='center', weight='bold', size=11.8)
        ax = fig.add_axes([x, .202, .224, .5])
        ax.spines[:].set_visible(False)
        ax.patch.set_visible(False)
        ax.set_xlim(*limits)
        ax.set_ylim(7.57, -.57)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.tick_params(length=0, labelsize=10.7, pad=6)
        ax.grid(axis='x', color=grid)
        ax.set_axisbelow(True)
        ax.axvline(0., color='#839bad', lw=1.2)
        if j == 0:
            ax.plot([-.81, 3.4], [3.5, 3.5], color=grid, lw=1.25, clip_on=False,
                    transform=ax.get_yaxis_transform())
        for i, ((m, lo, hi), group) in enumerate(zip(rows, labels, strict=True)):
            if not limits[0] < lo <= m <= hi < limits[1]:
                raise ValueError('interval outside plot region')
            if j == 0:
                for xx, label in zip(text_x, group, strict=True):
                    ax.text(xx, i, label, transform=ax.get_yaxis_transform(), size=11.7,
                            weight='bold' if xx < -.6 else 'normal', ha='center', va='center')
            color = '#007b69' if lo > 0. else '#b4462e' if hi < 0. else '#647687'
            ax.hlines(i, 0., m, color=color, lw=3.6, alpha=.22)
            ax.errorbar(m, i, xerr=[[m-lo], [hi-m]], fmt='o', capsize=4., markersize=5.8,
                        color=color, elinewidth=1.85, capthick=1.2)
            # Place the estimate on whichever side has more space.
            right = m < sum(limits)/2
            ax.annotate(f'{m:+.2f}'.replace('-', '−'), (hi if right else lo, i),
                        xytext=(6 if right else -6, 0), textcoords='offset points', va='center',
                        ha='left' if right else 'right', size=10.6, color=color, weight='bold',
                        bbox=dict(facecolor='white', edgecolor='none', pad=.4))
    fig.text(.031, .063, caption, color=muted, size=10.9)
    fig.savefig(target, dpi=132, facecolor='white')
    plt.close(fig)
