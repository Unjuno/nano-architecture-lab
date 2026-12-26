"""Optional visualization of the matched-prior contrasts in experiment 18."""
import csv

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def plot():
    with open('prior_control.csv') as f:
        rows = list(csv.DictReader(f))
    dims = [5, 8, 10, 12, 15]
    counts = [2, 4, 8]
    palette = LinearSegmentedColormap.from_list('change', ['#00746e', '#f7f7f4', '#ad4318'])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.5))
    fig.subplots_adjust(left=.09, right=.98, top=.73, bottom=.16, wspace=.16)
    for ax, metric, label in zip(axes, ['pooled', 'dimension', 'output'],
                                 ['Prior only', 'Average dimension', 'Average output']):
        data = {(int(r['dim']), int(r['groups'])): 1000*(float(r[metric])-float(r['base']))
                for r in rows}
        z = np.array([[data[d, k] for k in counts] for d in dims])
        ax.imshow(z, cmap=palette, vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(len(counts)), [str(k) for k in counts])
        ax.set_yticks(range(len(dims)), [str(d) for d in dims] if ax is axes[0] else [])
        ax.tick_params(length=0, pad=6)
        ax.set_title(label, pad=9, fontsize=12)
        for (i, j), value in np.ndenumerate(z):
            ax.text(j, i, f'{value:+.3f}', ha='center', va='center',
                    color='white' if abs(value) > .67 else '#142433', fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('True dimension')
    fig.text(.09, .92, 'Change in mean recall error × 1,000', size=16, weight='bold')
    fig.text(.09, .84, 'Negative values improve on the unpartitioned baseline. Colors saturate at ±1.', size=10)
    fig.text(.535, .035, 'Group count k  ·  Total prior weight 4k in each panel', ha='center')
    fig.savefig('partition.png', dpi=160)


if __name__ == '__main__':
    plot()
