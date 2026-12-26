"""Plot the clipping-order contrast and the independent power control."""
import csv

import matplotlib.pyplot as plt
import numpy as np


def plot():
    with open('cap_holdout.csv') as f:
        main = [r for r in csv.DictReader(f)
                if r['groups'] == '8' and r['prior_per_group'] == '0.5']
    with open('cap_power.csv') as f:
        control = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.25))
    fig.subplots_adjust(left=.08, right=.98, bottom=.16, top=.74, wspace=.24)
    for ax, data, field, metric, se, labels, title in [
        (axes[0], main, 'cap', 'vs_base', 'vs_base_se',
         [('before', 'Cap each group'), ('after', 'Cap the mean'), ('uncapped', 'No cap')],
         'Change from unpartitioned baseline'),
        (axes[1], [r for r in control if r['cap'] == 'uncapped'], 'power',
         'vs_after', 'after_se', [('raw', 'Raw'), ('calibrated', 'Power calibrated')],
         'No cap minus capped mean')]:
        ax.axhline(0, color='#334155', linewidth=1)
        ax.grid(axis='y', alpha=.2)
        for i, (code, label) in enumerate(labels):
            rows = sorted((r for r in data if r[field] == code), key=lambda r: int(r['dim']))
            x = np.array([int(r['dim']) for r in rows])
            y = np.array([float(r[metric]) for r in rows])*1000
            err = np.array([float(r[se]) for r in rows])*1960
            ax.errorbar(x+(i-(len(labels)-1)/2)*.24, y, yerr=err, label=label,
                        fmt=['o', 's', '^'][i], color=['#156e76', '#b94d21', '#554499'][i],
                        capsize=3, markersize=5)
        ax.set_xticks([5, 10, 12, 15])
        ax.set_xlabel('True dimension')
        ax.set_title(title, loc='left', size=11)
        ax.spines[['right', 'top']].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.text(.08, .91, 'Change in recall error × 1,000', size=16, weight='bold')
    fig.text(.08, .835, 'Eight groups, total prior weight 4. Negative values favor the tested method. Bars show ±1.96 paired SE.', size=10)
    fig.savefig('cap_order.png', dpi=160)


if __name__ == '__main__':
    plot()
