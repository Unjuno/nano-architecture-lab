"""Compare a bounded age-indexed ring with associative delayed-write recall."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from sign_capacity import LABELS, LENGTHS, checkpoints, data
from sign_memory import DeltaMemory, fourier, frequencies
from value_switch import decide

SIZES = (8, 24, 48, 96, 192)
RULES = ('exact', 'delta', *(f'last{k}' for k in SIZES), 'hybrid48')
FIELDS = ('gain', 'vs_delta', 'vs_exact', 'margin80', 'action_error')


class Recent:
    """Store three-way decisions in age order, plus a running mean for fallback."""

    def __init__(self, shape, size):
        self.codes = np.zeros((*shape, size), dtype=np.int8)
        self.total = np.zeros(shape)
        self.count = 0

    def push(self, dot):
        self.codes[..., self.count % self.codes.shape[-1]] = decide(dot)
        self.total += dot
        self.count += 1

    def read(self, age):
        age = np.atleast_1d(age)
        if (age.ndim != 1 or not np.issubdtype(age.dtype, np.integer)
                or not self.count or np.any((age < 1) | (age > self.count))):
            raise ValueError('expected ages between one and the available history')
        index = (self.count-age) % self.codes.shape[-1]
        return np.where(age <= min(self.count, self.codes.shape[-1]),
                        self.codes[..., index], decide(self.total/self.count)[..., None])


def trial(seed, batch=8, lengths=LENGTHS, rho=.93):
    keys, values = data(seed, batch, max(lengths), rho)
    count = len(LABELS)
    v = values[:, 1:]
    dots = (v[:, 1:]*v[:, :-1]).sum(2).reshape(count, batch, -1)
    features = fourier(keys[:, 1:], frequencies(16, seed))
    memory = DeltaMemory(batch, 256, count)
    buffers = [Recent((count, batch), k) for k in SIZES]
    written = 0
    rows = []
    for n, neutral, positive, delta in checkpoints(keys, values, lengths):
        while written < n-1:
            t = dots[..., written]
            memory.write(features[:, written], t.T)
            for buffer in buffers:
                buffer.push(t)
            written += 1
        ages = np.arange(written, 0, -1)
        exact = decide(dots[..., :written])
        approx = decide(memory.read(features[:, :written]))
        pooled = np.broadcast_to(decide(dots[..., :written].mean(2, keepdims=True)), exact.shape)
        recent = [b.read(ages) for b in buffers]
        hybrid = np.where(ages <= 48, recent[SIZES.index(48)], approx)
        modes = np.stack([pooled, exact, approx, *recent, hybrid])
        on = np.where(modes > 0, positive[:, None], (modes == 0) & neutral[:, None])
        loss = (on*delta[..., :-1]).sum(-1)/n
        gain = loss[0]-loss[1:]
        error = (on[1:] != on[1]).mean(-1)
        rows.append(np.stack([gain, gain[1]-gain, gain[0]-gain, .8*gain[0]-gain,
                              error], axis=-1).mean(2))
    return np.array(rows)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['length', 'rule', 'corr', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        x = np.array(pool.map(trial, range(40400, 40464)))
    stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
    for n, block in zip(LENGTHS, stats, strict=True):
        for name, table in zip(RULES, block, strict=True):
            for label, row in zip(LABELS, table, strict=True):
                writer.writerow([n, name, label, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    run(sys.stdout)
