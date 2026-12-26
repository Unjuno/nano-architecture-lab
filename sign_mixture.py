"""Hold the state at 256 scalars and divide the frequencies across two scales."""
import sys

import numpy as np

from correlated_power import report
from sign_noise import FIELDS, LABELS, NOISE, trial as simulate

SCALES = (.2, .275, .35, np.repeat([.2, .35], 64))
RULES = ('pooled', 'exact', *(f'{name}_{noise}' for name in ('narrow', 'mid', 'wide', 'mixed')
                             for noise in NOISE))
METRICS = (*FIELDS, 'vs_narrow', 'vs_mid', 'vs_wide')


def trial(old, new, rho, noise, seed, batch=16):
    x = simulate(old, new, rho, noise, seed, batch, scales=SCALES, ternary=False)
    # Pair only rows with matching query noise. The references use clean keys.
    risk = x[:, :, FIELDS.index('vs_none')]
    controls = risk[2:].reshape(len(SCALES), len(NOISE), -1)[:3]
    indices = np.maximum(0, np.arange(len(x))-2) % len(NOISE)
    return np.concatenate([x, (risk-controls[:, indices]).transpose(1, 2, 0)], axis=2)


if __name__ == '__main__':
    report(sys.stdout, trial, range(40200, 40232), RULES, LABELS, METRICS)
