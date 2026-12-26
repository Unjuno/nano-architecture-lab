"""Optional Matplotlib plot of paired differences on the second seed set."""
import csv

import matplotlib.pyplot as plt
import numpy as np


def plot():
    with open('order_holdout.csv') as source:
        data = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
    fig.suptitle('First-key error difference   /   fixed minus dynamic', fontsize=15)
    for ax, direction, title in zip(axes, ('high_first', 'high_last'),
                                    ('Similar keys earlier', 'Similar keys later')):
        ax.set_title(title, loc='left')
        ax.axhline(0, color='#202932', lw=1)
        ax.grid(axis='y', alpha=.18)
        ax.spines[['right', 'top']].set_visible(False)
        for count, budget, color, marker in [(32, 8, '#00796b', 'o'),
                                             (32, 16, '#c14419', '^'),
                                             (64, 8, '#524aa1', 's'),
                                             (64, 16, '#17648e', 'D')]:
            rows = [r for r in data if r['direction'] == direction and
                    int(r['count']) == count and int(r['budget']) == budget]
            x = [100 * int(r['sorted_positions']) / (count - 1) for r in rows]
            y = np.array([float(r['fixed_dynamic']) for r in rows])
            width = 3.5 * np.array([float(r['fd_se']) for r in rows])
            ax.fill_between(x, y-width, y+width, alpha=.13, color=color)
            ax.plot(x, y, marker=marker, ms=4, color=color, label=f'{count} / {budget}')
        ax.set_xlabel('Noninitial positions selected for sorting (%)')
        ax.set_xticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel('Error difference  (negative favors fixed)')
    axes[0].legend(title='Keys / writes', loc='lower left', frameon=False, fontsize=9)
    fig.savefig('order_bias.png', dpi=160)


if __name__ == '__main__':
    plot()
