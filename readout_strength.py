"""Choose correction strength from realized recurrent reads, with paired value redraws."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from history_conflict import (AGES, COUNT, MID, PATTERNS, PULSE, RHOS, SEEDS, calibrate,
                              check_levels, collect, intervals, read_scales, read_tables)
from routed_loss import (BATCH, KEEP, LENGTH, candidates, decide, fractions, readout_terms,
                         sums, trajectories)
from correlated_power import chain

TEST = range(56200, 56712)


def power_score(power, gate, weights, local, gain):
    """Predict only the change in the power term relative to a unit read."""
    residual = sums(gate[None]**2*(power-1))
    return (weights*gain*(local+1.125*gain)*residual).sum(-1)*(1.5/LENGTH)


def replay(keys, values):
    anchor = np.zeros((len(keys), 1, 16))
    anchor[:, 0, 0] = 1.
    anchored = np.concatenate([anchor, keys], axis=1)
    _, neutral, positive, g, mult, power, signal = next(
        readout_terms(anchored, np.concatenate(values), (LENGTH,)))
    dots = (values[:, :, 1:-1]*values[:, :, 2:]).sum(-1)
    mode = decide(dots.mean(-1))
    np.testing.assert_array_equal(mode, np.broadcast_to(mode[0], mode.shape))
    pooled = np.where(mode[0] > 0, positive, (mode[0] == 0) & neutral)
    n = LENGTH-1-KEEP
    native = g[:, :n]*np.where(pooled[:, None], mult, 1.)
    if (2*native > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    return native, power[..., :n], signal[..., :n]


def simulate(keys, values, weights, local, gain):
    gate, power, signal = replay(keys, values)
    score = power_score(power-.03**2, gate, weights, local, gain)
    a = sums(gate[None]**2*power)/LENGTH
    b = sums(gate[None]*signal)/LENGTH
    linear, q, _, full = fractions(weights, local, gain, a, b)
    tail = keys[:, -2*KEEP-1:]
    dots = (tail[:, 1:]*tail[:, :-1]).sum(-1)
    recent = dots[:, -KEEP:].mean(-1) > MID
    longer = dots.mean(-1) > MID
    return score, recent, longer, linear, q, full


def sample(seeds, scales, levels, training, evaluator=simulate, streams=(46, 82),
           *, with_corr=False, falling_pulse_only=False):
    if len(streams) < 2:
        raise ValueError("expected at least two draws")
    inputs = []
    for i, seed in enumerate(seeds):
        idx, corr, w, local, gain = candidates(seed, scales, levels, training)
        if not len(idx):
            continue
        draws = []
        for stream in streams:
            raw = np.random.default_rng([seed, stream]).normal(size=(BATCH, LENGTH+1, 16))
            draws.append(raw[idx])
        values = chain(np.concatenate(draws), np.tile(corr, (len(draws), 1)))
        draws = np.split(values, len(draws))
        # Durations and directions share innovations but have independent states.
        # A pulse-only experiment can omit the other trajectories before replay.
        directions = (RHOS,) if falling_pulse_only else (RHOS, RHOS[::-1])
        durations = (PULSE,) if falling_pulse_only else (LENGTH, PULSE)
        for j, (before, after) in enumerate(directions):
            keys = trajectories(seed, before, after, BATCH, AGES, durations=durations)
            paths = keys[:, :, idx].reshape(-1, LENGTH, 16)
            indices = np.indices((len(durations), len(AGES), len(idx))).reshape(3, -1)
            if falling_pulse_only:
                indices[0] = PATTERNS.index('pulse')
            dest = np.column_stack([np.full(len(paths), i), np.full(len(paths), j),
                                    indices[0], indices[1]])
            inputs.append((dest, paths, *(x[indices[2]] for x in (*draws, w, local, gain))))
            if with_corr:
                inputs[-1] += (corr[indices[2]],)
    if inputs:
        dest, paths, *args = map(np.concatenate, zip(*inputs))
        n = len(streams)
        return dest, evaluator(paths, np.stack(args[:n]), *args[n:])
    return None


FIELDS = ('active', 'strong', 'disagree', 'vs_swap', 'vs_96', 'vs_192', 'vs_full',
          'vs_reverse', 'vs_strong', 'vs_weak', 'vs_none', 'swap_power', 'swap_signal')


def compare(score, recent, longer, linear, q, full):
    if score.shape[0] != 2:
        raise ValueError('expected two paired redraws')
    flags = score < 0
    strong = 1.5*linear+2.25*q
    weak = .75*linear+.75**2*q
    def loss(flag):
        return np.where(flag, strong, weak)
    chosen = loss(flags)
    swapped = chosen-loss(flags[::-1])
    # The unit reference and noise offset cancel when averaging paired differences.
    power_part = (flags.astype(float)-flags[::-1])*score
    return np.stack([np.ones_like(full), flags, flags != flags[::-1], swapped,
                     chosen-loss(recent), chosen-loss(longer), chosen-full,
                     chosen-loss(~flags), chosen-strong, chosen-weak, chosen,
                     power_part, swapped-power_part], axis=-1).mean(0)


def aggregate(n, records):
    result = np.zeros((n, 2, len(PATTERNS), len(AGES), len(FIELDS)))
    if records is not None:
        dest, terms = records
        np.add.at(result, tuple(dest.T), compare(*terms))
    return result/COUNT


def report(out, y):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'pattern', 'age', *FIELDS, *[f+'_se' for f in FIELDS],
                     *[f+s for f in FIELDS[3:] for s in ('_lower', '_upper')]])
    both = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    grouped = np.concatenate([both, both.mean(3, keepdims=True)], axis=3)
    data = grouped.reshape(len(y), -1, len(FIELDS))
    bounds = intervals(data[..., 3:].reshape(len(y), -1))[:, :2].reshape(data.shape[1], -1)
    stats = np.column_stack([data.mean(0), data.std(0, ddof=1)/np.sqrt(len(y)), bounds])
    labels = [(a, b, p, age) for a, b in (RHOS, RHOS[::-1], ('both', 'both'))
              for p in PATTERNS for age in (*AGES, 'all')]
    for label, row in zip(labels, stats, strict=True):
        writer.writerow([*label, *[f'{v:.12g}' for v in row]])


def run(out, scales, levels, training, seeds=TEST):
    check_levels(levels)
    batches = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    with Pool(4) as pool:
        records = pool.starmap(sample, [(s, scales, levels, training) for s in batches])
    report(out, np.concatenate([aggregate(len(s), r) for s, r in zip(batches, records, strict=True)]))


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    run(sys.stdout, scales, levels, training)
