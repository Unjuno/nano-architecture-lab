"""Perturb only the auxiliary query, pairing feature scales and target encodings."""
import sys

import numpy as np

from correlated_power import report
from dimension_shift import BEFORE, shift_keys
from rank_gain import perturb
from sign_alignment import CONDITIONS, LABELS, generate
from sign_memory import DeltaMemory, FIELDS, fourier, frequencies, score
from value_switch import decide, trace

NOISE = (0., .1, .2, .4)
SCALES = (.2, .35)
RULES = ('pooled', 'exact', *(f'{code}_{scale}_{noise}' for scale in SCALES
                             for noise in NOISE for code in ('raw', 'ternary')))


def trial(old, new, rho, noise, seed, batch=16, scales=SCALES, ternary=True):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    omega = frequencies(keys.shape[-1], seed)
    queries = [perturb(keys, seed+100000, amount)[:, 1:] for amount in NOISE]
    count = len(CONDITIONS)
    banks = []
    for scale in scales:
        features = [fourier(q, omega, scale) for q in queries]
        banks.append((DeltaMemory(batch, 256, 2*count if ternary else count), features))
    rows = trace(old, new, rho, noise, seed, batch, BEFORE, CONDITIONS, generate)
    result = []
    written = 0
    for dots, _, neutral, positive, delta in rows:
        dots = dots.reshape(count, batch, -1)
        n = dots.shape[-1]
        while written < n:
            target = dots[:, :, written].T
            codes = np.concatenate([target, decide(target)], axis=1) if ternary else target
            for memory, features in banks:
                memory.write(features[0][:, written], codes)
            written += 1
        estimates = [np.broadcast_to(dots.mean(-1, keepdims=True), dots.shape), dots]
        for memory, features in banks:
            for q in features:
                prediction = memory.read(q[:, :n])
                if ternary:
                    raw, discrete = np.split(prediction, 2)
                    # Reuse the +/- .15 decision cutoffs for a +/- .5 ternary boundary.
                    estimates.extend([raw, discrete*.3])
                else:
                    estimates.append(prediction)
        y = score(np.stack(estimates), neutral.reshape(count, batch),
                  positive.reshape(count, batch), delta.reshape(count, batch, -1))
        result.append(y.mean(2))
    return np.mean(result, axis=0)


if __name__ == '__main__':
    report(sys.stdout, trial, range(40000, 40032), RULES, LABELS, FIELDS)
