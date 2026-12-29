"""Draw paired contrasts with shared row labels, simultaneous intervals and numeric means."""
import numpy as np


def render(data, *, title, subtitle, annotation, caption, headers, labels, panels, target,
           decimals=2, groups=3):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    if (len(panels) != 3 or len(headers) != 3 or groups < 1 or len(labels) % groups or
            data.shape != (3, len(labels), 3)):
        raise ValueError('expected three panels, three headings and equal-sized groups of rows')
    fig = plt.figure(figsize=(13.6, 8.3))
    fig.text(.032, .924, title, weight='bold', size=17)
    fig.text(.032, .865, subtitle, size=11.6, color=muted)
    y_top, y_bottom = .764, .203
    for x, label in zip((.056, .125, .177), headers, strict=True):
        fig.text(x, .789, label, weight='bold', ha='center', size=11.4)
    for j, ((name, area, ticks), rows) in enumerate(zip(panels, data, strict=True)):
        start = .219+.256*j
        fig.text(start+.114, .789, name, ha='center', size=12.6, weight='bold')
        ax = fig.add_axes([start, y_bottom, .176, y_top-y_bottom])
        ax.set_xlim(*area)
        ax.patch.set_visible(False)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.set_ylim(len(labels)-.5, -.5)
        ax.tick_params(length=0, labelsize=10., pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x', color=grid)
        ax.axvline(0, color='#819aa9', lw=1.3)
        for idx in range(1, groups):
            y = idx*len(labels)/groups-.5
            if not j:
                ax.plot([-1.08, 4.25], [y, y], color=grid, transform=ax.get_yaxis_transform(),
                        lw=1.3, clip_on=False)
        for i, (row, names) in enumerate(zip(rows, labels, strict=True)):
            mean, lo, hi = row
            if not area[0] < lo <= mean <= hi < area[1]:
                raise ValueError('invalid interval or axis limits')
            if not j:
                y = y_top-(i+.5)*(y_top-y_bottom)/len(labels)
                for c, (x, label) in enumerate(zip((.056, .125, .177), names, strict=True)):
                    fig.text(x, y, label, ha='center', va='center', weight='bold' if not c else 'normal',
                             size=10.9)
            color = '#007664' if lo > 0 else '#a34422' if hi < 0 else '#617585'
            ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o', color=color, capsize=3.3,
                        elinewidth=1.55, ms=5.7)
            ax.text(1.34, i, f'{mean:+.{decimals}f}'.replace('-', '−'), ha='right', va='center', color=color,
                    transform=ax.get_yaxis_transform(), size=10.5, weight='bold')
    fig.text(.032, .102, annotation, color=muted, size=10.9)
    fig.text(.032, .049, caption, color=muted, size=10.6)
    fig.savefig(target, dpi=132, facecolor='white')
    plt.close(fig)
