"""Separate recall age from total writes for the delayed auxiliary memory."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from adaptive_gain import dimensions
from correlated_power import chain
from dimension_shift import BEFORE, METHODS, shift_keys, step
from key_chain import tangent_samples
from key_switch import path_gate
from lab import step as write
from partition_gate import estimates
from power_threshold import CUT
from rank_window import rolling
from sign_alignment import CONDITIONS, LABELS, generate
from sign_memory import DeltaMemory, fourier, frequencies
from streaming_power import MeanPower
from value_switch import decide, schedule

LENGTHS = (48, 96, 192, 384, 768)
WIDTHS = (16, 64, 256)
AGES = (1, 9, 25, 49, 97, 193, 385, 769)
FIELDS = ('mode_error', 'action_error', 'exact_gain', 'gain', 'margin80', 'vs_none')


def data(seed, batch, length, rho=.93):
    """Preserve the original 48 draws, then continue in the same 10-D span."""
    keys = shift_keys(5, 10, seed, rho, batch)
    rng = np.random.default_rng([seed, 41])
    raw = rng.normal(size=(batch, 49, 16))
    values = generate(raw, schedule(48, BEFORE, CONDITIONS), rng)
    if length < 48:
        raise ValueError('length must be at least 48')
    if length == 48:
        return keys, values
    rng = np.random.default_rng([seed, 43])
    extra = length-48
    draws = rng.normal(size=(extra, batch, 10)).transpose(1, 0, 2)
    tail = np.zeros((batch, extra, 16))
    # The reflection in shift_keys acts within coordinates 1 through 10.
    tail[:, :, 1:11] = chain(np.concatenate([keys[:, -1:, 1:11], draws], axis=1), rho)[:, 1:]
    raw = np.random.default_rng([seed, 44]).normal(size=(extra, batch, 16)).transpose(1, 0, 2)
    jitter = np.random.default_rng([seed, 45]).uniform(-.4, .4, size=(extra, batch)).T
    ends = []
    for i, (_, mean) in enumerate(CONDITIONS[:2]):
        start = values[i*batch:(i+1)*batch, -1:]
        ends.append(chain(np.concatenate([start, raw], axis=1), mean+jitter)[:, 1:])
    ends.append(raw/np.linalg.norm(raw, axis=2, keepdims=True))
    return np.concatenate([keys, tail], axis=1), np.concatenate([values, np.concatenate(ends)], axis=1)


def readout_terms(keys, values, lengths):
    """Replay gate history, computing readout losses only at requested endpoints."""
    batch = len(keys)
    count, remainder = divmod(len(values), batch)
    if remainder or not count:
        raise ValueError("expected complete value batches for each key sequence")
    state = np.zeros((len(values), 16, 16))
    tracker = MeanPower(keys[:, 0])
    high = None
    bypass = np.zeros((len(METHODS), batch), bool)
    levels = rolling(keys[:, 1:], lengths=lengths, windows=(0, 20))
    overlap = np.clip(abs((keys[:, 1:-1]*keys[:, 2:]).sum(2)), 0., 1.)
    samples = tangent_samples(keys[:, 1:])
    for n in range(keys.shape[1]):
        key = np.tile(keys[:, n], (count, 1))
        state, _ = write(state, key, values[:, n], key)
        if n:
            power = tracker.push(keys[:, n])
        if n < BEFORE:
            continue
        # Only bypass carries into the next step for full and recent.
        level = next(levels)[1] if n in lengths else np.zeros((2, batch))
        x = samples[:, :n-2]
        pooled = np.clip(1+(4+x.shape[1])/(4/14+x.sum(1)), 2, 15)
        recent = estimates(x[:, -10:], [np.arange(10)], 4)[:, 0]
        adj = overlap[:, :n-1]
        high, bypass, active, gain = step(level, adj, pooled, recent, 10, high, bypass)
        if n not in lengths:
            continue
        k = keys[:, 1:n+1]
        g = path_gate(adj**2, dimensions(k)[0])
        multiplier = np.where(active[0], gain, 1.19)[:, None]
        reads = np.tile(k, (count, 1, 1)) @ state
        p = ((reads**2).sum(2)+.03**2).reshape(count, batch, n)
        s = (reads*values[:, 1:n+1]).sum(2).reshape(count, batch, n)
        neutral = active[0] | (active[2] & (power < CUT))
        yield n, neutral, active[0] | active[2], g, multiplier, p, s


def checkpoints(keys, values, lengths):
    for n, neutral, positive, g, multiplier, p, s in readout_terms(keys, values, lengths):
        up = np.minimum(1., g*multiplier)
        delta = (up-g)*((up+g)*p-2*s)
        yield n, neutral, positive, delta


def measure(pred, dots, neutral, positive, delta):
    n = delta.shape[-1]
    estimates = np.stack([np.broadcast_to(dots.mean(2, keepdims=True), dots.shape), dots, *pred])
    mode = decide(estimates)
    on = np.where(mode > 0, positive[:, None], (mode == 0) & neutral[:, None])
    loss = on*delta[..., :-1]
    gain = loss[0]-loss[2:]
    exact = np.broadcast_to(loss[0]-loss[1], gain.shape)
    stats = np.stack([mode[2:] != mode[1], on[2:] != on[1], exact, gain,
                      .8*exact-gain, loss[2:]], axis=-1).mean(2)
    total = stats.mean(2)
    total[:, :, 2:] *= (n-1)/n
    yield 'all', total
    age = np.arange(n-1, 0, -1)
    for lo, stop in zip(AGES, AGES[1:]):
        selected = (age >= lo) & (age < stop)
        if selected.any():
            yield f'{lo}-{min(stop,n)-1}', stats[:, :, selected].mean(2)


def trial(seed, batch=8, lengths=LENGTHS, widths=WIDTHS):
    keys, values = data(seed, batch, max(lengths))
    v = values[:, 1:]
    dots = (v[:, 1:]*v[:, :-1]).sum(2).reshape(len(CONDITIONS), batch, -1)
    omega = frequencies(16, 0, max(widths))
    features = [fourier(keys[:, 1:], omega[:, :w//2]) for w in widths]
    states = [DeltaMemory(batch, w, len(CONDITIONS)) for w in widths]
    written = 0
    results = {}
    for n, neutral, positive, delta in checkpoints(keys, values, lengths):
        while written < n-1:
            for m, x in zip(states, features, strict=True):
                m.write(x[:, written], dots[:, :, written].T)
            written += 1
        pred = [m.read(x[:, :written]) for m, x in zip(states, features, strict=True)]
        for age, row in measure(pred, dots[:, :, :written], neutral, positive, delta):
            results[n, age] = row
    return results


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['length', 'age', 'width', 'corr', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        runs = pool.map(trial, range(40300, 40332))
    for key in runs[0]:
        x = np.array([r[key] for r in runs])
        stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=2)
        for w, block in zip(WIDTHS, stats, strict=True):
            for c, row in zip(LABELS, block, strict=True):
                writer.writerow([*key, w, c, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    run(sys.stdout)
