"""Test whether expiring old directions completely helps after rotation."""
import sys

import numpy as np

from compressed_power import LENGTHS
from rank_shift import run

WINDOWS = (0, 20, 24, 28)


def rolling(keys, lengths=LENGTHS, windows=WINDOWS):
    batch, _, width = keys.shape
    scatter = np.zeros((len(windows), batch, width, width))
    history = np.zeros((max(windows), batch, width))
    for i, k in enumerate(keys.transpose(1, 0, 2)):
        scatter += k[:, :, None]*k[:, None, :]
        for j, window in enumerate(windows):
            if window and i >= window:
                old = history[(i-window) % len(history)]
                scatter[j] -= old[:, :, None]*old[:, None, :]
        history[i % len(history)] = k
        if i+1 in lengths:
            mass = np.array([min(w or i+1, i+1) for w in windows])
            yield i+1, np.linalg.eigvalsh(scatter)[..., -14]/mass[:, None]


if __name__ == '__main__':
    run(sys.stdout, range(32600, 32632), rolling, WINDOWS, 'window', control=False)
