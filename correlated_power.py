"""Test the cross term of a Markov chain of unit values at fixed key paths."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from lab import step, unit
from lag_gain import CELLS
from lag_quota import PAIRS
from power_threshold import CUT
from rank_gain import perturb
from streaming_power import MeanPower
from trend_gain import classify

CORRS = (-.8, -.4, 0., .4, .8)
RULES = ('keys', 'corrected', 'measured', 'always')
FIELDS = ('power_bias', 'power_mae', 'rate', 'vs_full', 'vs_none', 'vs_keys')


class MarkovPower(MeanPower):
    """Track E[M M^T] for E[v_t | past] = corr * v_{t-1}, unit values."""

    def __init__(self, anchor):
        super().__init__(anchor)
        self.h = anchor.copy()

    def push(self, key, *, corr, alpha=1., beta=1.):
        k = np.asarray(key, dtype=self.c.dtype)
        r = np.broadcast_to(corr, (len(k),))[:, None]
        z = alpha*r*(self.h-beta*k*(k*self.h).sum(1, keepdims=True))
        kk = self._update(k, alpha, beta)
        cross = beta*z[:, :, None]*k[:, None, :]
        self.c += cross+cross.transpose(0, 2, 1)
        self.h = z+beta*k
        result = None
        if self.count:
            result = np.einsum('bij,bij->b', self.c, self.queries)/self.count
        self.queries += kk
        self.count += 1
        return result


def chain(raw, corr):
    """Independent isotropic tangent innovations, scalar or per-step adjacent cosine."""
    values = np.empty_like(raw)
    values[:, 0] = unit(raw[:, 0])
    for i in range(1, raw.shape[1]):
        prev, draw = values[:, i-1], raw[:, i]
        tangent = unit(draw-prev*(draw*prev).sum(1, keepdims=True))
        c = corr if np.ndim(corr) == 0 else corr[:, i-1:i]
        values[:, i] = c*prev+np.sqrt(1-c**2)*tangent
    return values


def effects(g, p, s, gain):
    up = np.minimum(1., g*gain)
    return ((up-g)*((up+g)*(p+.03**2)-2*s)).mean(-1)


def score(g, active, gain, p, s, proxy, corrected):
    measured = p[:, :-1].mean(1)
    estimates = np.stack([proxy, corrected, measured])
    extra = active[2] & ~active[0]
    masks = np.vstack([estimates < CUT, np.ones_like(extra)]) & extra
    base = active[0]*effects(g, p, s, gain[:, None])
    change = masks*effects(g, p, s, 1.19)
    error = np.vstack([estimates-measured, np.full_like(measured, np.nan)])
    return np.stack([error, abs(error), masks, change, base+change, change-change[0]], axis=-1)


def trial(old, new, rho, noise, seed, batch=16, width=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    raw = np.random.default_rng([seed, 40]).normal(size=(*keys.shape[:2], width))
    values = np.concatenate([chain(raw, c) for c in CORRS])
    corr = np.repeat(CORRS, batch)
    count = len(CORRS)
    state = np.zeros((len(values), keys.shape[2], width))
    tracker = MarkovPower(np.tile(keys[:, 0], (count, 1)))
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.19,), with_power=True)
    rows = []
    for n in range(keys.shape[1]):
        key = np.tile(keys[:, n], (count, 1))
        state, _ = step(state, key, values[:, n], key)
        if n:
            corrected = tracker.push(key, corr=corr)
        if n <= BEFORE:
            continue
        active, _, _, power, g = next(trace)
        k = keys[:, 1:n+1]
        overlap = np.clip(abs((k[:, 1:]*k[:, :-1]).sum(2)), 0., 1.)
        gain = np.where(classify(overlap) == 2, 1.17, 1.13)
        reads = np.tile(k, (count, 1, 1)) @ state
        p = (reads**2).sum(2)
        s = (reads*values[:, 1:n+1]).sum(2)
        y = score(np.tile(g, (count, 1)), np.tile(active, (1, count)), np.tile(gain, count),
                  p, s, np.tile(power[:, :-1].mean(1), count), corrected)
        rows.append(y.reshape(len(RULES), count, batch, len(FIELDS)).mean(2))
    return np.mean(rows, axis=0)


def report(out, simulate, seeds, rules, corrs, fields):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'corr', 'rule',
                     *fields, *[f+'_se' for f in fields]])
    with Pool(4) as pool:
        for pair in PAIRS:
            cells = np.array([pool.starmap(simulate, [(*pair, *cell, seed)
                                                   for seed in seeds])
                              for cell in CELLS])
            for cell, x in zip((*CELLS, ('all', 'all')), [*cells, cells.mean(0)], strict=True):
                stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
                for rule, block in zip(rules, stats, strict=True):
                    for c, row in zip(corrs, block, strict=True):
                        writer.writerow([*pair, *cell, c, rule,
                                         *['' if np.isnan(v) else f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    report(sys.stdout, trial, range(39300, 39332), RULES, CORRS, FIELDS)
