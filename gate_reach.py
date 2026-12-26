"""Trace changed parity decisions through gain, gate energy and conditional readout loss."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from alternating_gate import contributions, masks
from block_fallback import sums
from parity_shift import CASES, STRESS, alignments, flags, observations, read_scales, read_tables

SAMPLES = ((.98, range(47100, 47292)), (.93, range(47300, 47428)))


def trial(seed, scales, rho):
    x, g = observations(seed, scales, rho=rho, with_gate=True)
    return np.concatenate([x, sums(g*g)[..., None]], axis=-1)


def collect(rho, seeds, scales):
    with Pool(4) as pool:
        return np.array(pool.starmap(trial, [(s, scales, rho) for s in seeds]))


def trace(x, levels, *, by_age=False):
    """Per-record totals, keeping the subset indicator separate from the intervention."""
    code = x[..., 0].astype(int)
    a, b, energy = np.moveaxis(x[..., 1:], -1, 0)
    decision = flags(*np.moveaxis(alignments(code), -1, 0))
    removed = decision['joint'] & ~decision['four_votes']
    kept = decision['four_votes']
    m = levels[code]
    eligible, turn, _ = masks(code)
    old = m+sum(contributions(m, turn))
    d = m+sum(contributions(m, eligible))-old
    changed = d != 0
    loss = d*((2*old+d)*a-2*b)
    if by_age:
        # Seven disjoint 96-write intervals, ordered oldest to newest.
        def intervals(z):
            return z.reshape(*z.shape[:-1], 7, 4).sum(-1)
        parts = np.stack([intervals(z) for z in
                          (changed, energy, energy*d*d, abs(loss), loss)], axis=-1)
        return removed[..., None, None]*parts
    net = loss.sum(-1)
    # Shuffle the complete signed multiplier change, including zeros, over blocks.
    # The readout, original multiplier and native gate stay at their own positions.
    shape = (d*d).sum(-1)
    totals = np.stack([np.ones_like(net), changed.any(-1), changed.sum(-1),
                       energy.sum(-1), (energy*changed).sum(-1),
                       (energy*d*d).sum(-1), energy.mean(-1)*shape,
                       (a*d*d).sum(-1), a.mean(-1)*shape,
                       abs(loss).sum(-1), abs(net), net], axis=-1)
    return removed, kept, totals


FIELDS = ('rate', 'active_rate_given_flag', 'blocks_given_flag', 'gate_energy_share',
          'gate_weighted_change', 'gate_permuted', 'gate_ratio', 'readout_ratio',
          'abs_blocks', 'abs_records', 'net', 'within_retained', 'between_retained')


def metrics(rows):
    # Rows contain sums over selected records, followed by the full record count.
    n, active, blocks, energy, used, weighted, shuffled, power, ref, gross, absolute, net, size = (
        np.moveaxis(rows, -1, 0))
    def ratio(top, bottom):
        return np.divide(top, bottom, out=np.full_like(top, np.nan, dtype=float), where=bottom > 0)
    return np.stack([n/size, ratio(active, n), ratio(blocks, n), ratio(used, energy),
                     weighted/size, shuffled/size, ratio(weighted, shuffled), ratio(power, ref),
                     gross/size, absolute/size, net/size, ratio(absolute, gross),
                     ratio(abs(net), absolute)], axis=-1)


def summarize(mask, totals):
    selected = (totals*mask[..., None]).sum(axis=(2, 3))
    count = np.full((*selected.shape[:-1], 1), mask.shape[2]*mask.shape[3])
    rows = np.concatenate([selected, count], axis=-1)
    return np.concatenate([rows, rows[:, :len(CASES)].sum(1, keepdims=True)], axis=1)


def run(out, samples, levels):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'subset', 'records',
                     'selected', *FIELDS, 'net_se', 'gate_ratio_low', 'gate_ratio_high'])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    rng = np.random.default_rng(60)
    for rho, data in samples:
        x = data.reshape(len(data), -1, 2, *data.shape[2:])
        removed, kept, totals = trace(x, levels)
        weights = rng.multinomial(len(x), np.full(len(x), 1/len(x)), size=2000)
        for name, mask in [('removed', removed), ('kept', kept)]:
            rows = summarize(mask, totals)
            for label, y in zip(labels, rows.transpose(1, 0, 2), strict=True):
                sums_by_field = y.sum(0)
                net = y[:, -2]/y[:, -1]
                se = net.std(ddof=1)/np.sqrt(len(net))
                # Omit intervals when any seed resample lacks a nonzero correction.
                w, ref = (weights @ y[:, 5:7]).T
                ci = np.quantile(w/ref, [.025, .975]) if (ref > 0).all() else [np.nan]*2
                values = [*metrics(sums_by_field), se, *ci]
                writer.writerow([rho, *label, name, int(sums_by_field[-1]), int(sums_by_field[0]),
                                 *[f'{v:.10g}' if np.isfinite(v) else '' for v in values]])


def age_report(out, samples, levels):
    fields = ('blocks', 'gate_energy', 'weighted_change', 'abs_blocks', 'net')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'first_write', 'last_write', *fields, *[k+'_se' for k in fields]])
    for rho, data in samples:
        x = data[:, :2*len(CASES)]
        values = trace(x, levels, by_age=True).mean((1, 2))
        stats = np.column_stack([values.mean(0), values.std(0, ddof=1)/np.sqrt(len(x))])
        for i, row in enumerate(stats):
            writer.writerow([rho, max(2, 96*i+1), 96*(i+1), *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    samples = [(rho, collect(rho, seeds, scales)) for rho, seeds in SAMPLES]
    run(sys.stdout, samples, levels)
    with open(sys.argv[2], 'w') as stream:
        age_report(stream, samples, levels)
