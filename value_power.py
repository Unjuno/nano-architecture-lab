"""Does the power gate transfer from orthogonal to random unit values?"""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from lab import step
from lag_gain import CELLS
from lag_quota import PAIRS
from power_threshold import CUT
from rank_gain import perturb
from streaming_power import MeanPower, QueryPower
from trend_gain import classify

WIDTHS = (16, 64)
FIELDS = ('max_power_error', 'cut_flips', 'proxy_mae', 'action_diff',
          'actual_vs_proxy', 'actual_vs_full', 'proxy_vs_full', 'actual_vs_none', 'proxy_vs_none')


def evaluate(g, full, extra, gain, power, signal, actual, proxy):
    def effect(mult):
        up = np.minimum(1., g*mult)
        return ((up-g)*((up+g)*(power+.03**2)-2*signal)).mean(1)

    base = full*effect(gain[:, None])
    change = extra*effect(1.19)
    a, b = actual < CUT, proxy < CUT
    x, y = a*change, b*change
    direct = power[:, :-1].mean(1)
    return np.array([np.max(abs(actual-direct)), np.sum(a != (direct < CUT)),
                     abs(actual-proxy).mean(), (extra & (a != b)).mean(),
                     (x-y).mean(), x.mean(), y.mean(), (base+x).mean(), (base+y).mean()])


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    rng = np.random.default_rng([seed, 39])
    raw = rng.normal(size=(*keys.shape[:2], max(WIDTHS)))
    values = [raw[:, :, :w]/np.linalg.norm(raw[:, :, :w], axis=2, keepdims=True)
              for w in WIDTHS]
    states = [np.zeros((batch, keys.shape[2], w)) for w in WIDTHS]
    tracker = QueryPower(batch, keys.shape[2])
    proxy = MeanPower(keys[:, 0])
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.19,), with_power=True)
    rows = []
    for n in range(keys.shape[1]):
        key = keys[:, n]
        for i, v in enumerate(values):
            states[i], _ = step(states[i], key, v[:, n], key)
        if n == 0:
            continue
        estimated = proxy.push(key)
        # The two states share the same past query moment.
        if n > BEFORE:
            active, _, _, _, gate = next(trace)
            k = keys[:, 1:n+1]
            overlap = np.clip(abs((k[:, 1:]*k[:, :-1]).sum(2)), 0., 1.)
            gain = np.where(classify(overlap) == 2, 1.17, 1.13)
            result = []
            for state, v in zip(states, values, strict=True):
                actual = tracker.read(state)
                reads = k @ state
                p = (reads**2).sum(2)
                s = (reads*v[:, 1:n+1]).sum(2)
                result.append(evaluate(gate, active[0], active[2] & ~active[0],
                                       gain, p, s, actual, estimated))
            rows.append(result)
        tracker.add(key)
    return summarize(np.array(rows))


def summarize(x):
    y = x.mean(0)
    y[..., 0] = x[..., 0].max(0)
    y[..., 1] = x[..., 1].sum(0)
    return y


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'width', *FIELDS, 'actual_vs_proxy_se'])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(trial, [(*pair, *cell, seed)
                                                   for seed in range(39100, 39132)])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, summarize(cells)], strict=True):
                stats = summarize(x)
                se = x[:, :, 4].std(0, ddof=1)/np.sqrt(len(x))
                for w, row, err in zip(WIDTHS, stats, se, strict=True):
                    writer.writerow([*pair, *cell, w, *[f'{v:.10g}' for v in (*row, err)]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
