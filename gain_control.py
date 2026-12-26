"""Hold the multiplier fixed while replacing only the dimension estimate."""
import csv
import sys

import numpy as np

from gain_transfer import TRAIN, fit, moments, observations


def effect(g, p, s, gain):
    move = np.minimum(1., g*gain) - g
    return (move*(p*(2*g + move) - 2*s)).mean()


def trial(dim, seed, gain):
    effects = [np.mean([effect(g, p, s, gain)
                        for g, _, p, s in observations(dim, seed, known)])
               for known in (False, True)]
    return [*effects, effects[1] - effects[0]]


def run(out):
    gain = fit(np.mean([moments(*obs) for seed in TRAIN
                        for obs in observations(15, seed)], axis=0))['single']
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'gain', 'estimated', 'estimated_se', 'known', 'known_se',
                     'interaction', 'interaction_se'])
    for dim in (15, 12, 10, 5):
        x = np.array([trial(dim, seed, gain) for seed in range(31300, 31364)])
        stats = np.column_stack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))
        writer.writerow([dim, f'{gain:.10g}', *[f'{v:.10g}' for v in stats.flat]])


if __name__ == '__main__':
    run(sys.stdout)
