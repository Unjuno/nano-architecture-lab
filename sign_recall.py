"""Experiment 247. Infer the sign after observing one absolute adjacent cosine."""
import sys

import numpy as np

from augmented_row import axis, residual_axis, residual_cosine
from correlated_power import chain
from cosine_level import step_info
from dual_code import recall
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, innovations, schedules
from row_code import decompose, encode
from seed_report import report
from trace_read import dot, read

TEST = range(1260600, 1264696)
WIDTHS = (17, 24, 64, 256)
REGIMES = ('low', 'high', 'fall')
METHODS = 'KREHMB'
FIELDS = ('none', 'unique', 'both', 'sign_error', 'local_E', 'local_H', 'local_M', 'local_B')
SIGMA = .03


def sample(seeds, p, stream, mode):
    if mode not in REGIMES or p <= DIM:
        raise ValueError('bad value schedule')
    rng = [np.random.default_rng([seed, 247, stream, p]) for seed in seeds]
    raw = np.stack([g.normal(size=(LENGTH, p)) for g in rng])
    sign = np.stack([g.integers(0, 2, size=LENGTH-MARK-1) for g in rng])*2-1
    noise = np.stack([g.normal(size=(len(LAGS), DIM, p)) for g in rng])/np.sqrt(p)
    levels = np.full(LENGTH-MARK-1, .15 if mode == 'low' else .60)
    if mode == 'fall':
        levels[8:] = .15
    r = np.full((len(seeds), LENGTH), .6)
    r[:, MARK+1:] = sign*levels
    return chain(raw, r[:, 1:]), r, noise


def path(keys, bank, corr, noise, regime):
    n = len(keys)
    p = bank.shape[-1]
    values = bank.reshape(2*n, LENGTH, p)
    corr = corr.reshape(2*n, LENGTH)
    state = np.zeros((2*n, DIM, p))
    terms = np.zeros((2*n, len(FIELDS)))
    scores = []
    for j in range(LENGTH):
        k = np.tile(keys[:, j], (2, 1))
        v = values[:, j]
        if j > MARK:
            inside = before.decode(q)
            if j == MARK+1:
                level = np.abs(dot(inside[0], v))
                if np.max(np.abs(level-np.abs(corr[:, j]))) > 1.e-10:
                    raise ArithmeticError('first measurement failed')
                temp = inside
            else:
                unit, e, info = step_info(state, before, probe, v, level)
                projected = read(state, probe)
                _, inv = residual_axis(before, v)
                r = residual_cosine(projected, v, inv, corr[:, j], single=p == DIM+1)
                c = np.stack([np.zeros_like(r), r, e, info.hard, info.mode, info.mean])
                temp = inside+(amount*c)[..., None]*unit
                if regime != 'fall' and np.any(info.feasible == 0):
                    raise ArithmeticError('true sign lost')
                if j-MARK > 8:
                    gaps = amount[1]**2*(c[2:]-r)**2
                    sign = dot(projected, v)*corr[:, j] < 0.
                    terms += np.column_stack([info.feasible == 0, info.feasible == 1,
                                              info.feasible == 2, sign, gaps.T])
        beta = 1. if j == MARK else .5
        state = write_with_prediction(state, k, v, alpha=.995, beta=beta)[0]
        if j < MARK:
            continue
        if j == MARK:
            target = v
            temp = np.broadcast_to(target, (len(METHODS), *v.shape))
        before = decompose(state)
        if not before.keep.all():
            raise ArithmeticError('rank loss')
        u, probe = axis(before, v)
        q = encode(state, temp)
        amount = dot(temp, u)
        amount[0] = 0.
        if p == DIM+1 and regime != 'fall':
            if np.max(abs(q[1]-q[-1])) > 1.e-7:
                raise ArithmeticError('missed the correct endpoint')
        if j-MARK in LAGS:
            eps = noise[:, :, len(scores)].reshape(state.shape)
            matrix = state @ state.swapaxes(1, 2)+SIGMA**2*np.eye(DIM)
            x = np.linalg.solve(matrix, q.transpose(1, 2, 0)).transpose(2, 0, 1)
            delta = recall(state+SIGMA*eps, x).output-target
            scores.append(np.mean(np.split(dot(delta, delta).T, 2), 0))
    return np.stack(scores, 1), np.mean(np.split(terms/(LENGTH-MARK-9), 2), 0)


def trial(seeds, widths=WIDTHS, regimes=REGIMES):
    a = schedules()[0]
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(a[1:], (len(seeds), LENGTH-1)))
    results, local = [], []
    for p in widths:
        scores, stats = [], []
        for mode in regimes:
            inputs = [np.stack(block) for block in zip(*(sample(seeds, p, stream, mode)
                                                        for stream in (1, 2)), strict=True)]
            loss, fields = path(keys, *inputs, mode)
            scores.append(loss)
            stats.append(fields)
        results.append(np.stack(scores, 1))
        local.append(np.stack(stats, 1))
    return np.stack(results, 1), np.stack(local, 1)


def metrics(loss, terms):
    if loss.shape[1:] != (4, 3, 4, 6) or terms.shape != (len(loss), 4, 3, 8):
        raise ValueError('incomplete sign panel')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, mode in enumerate(REGIMES):
            name = f'p={p} {mode}'
            panel = loss[:, i, j]
            local = dict(zip(FIELDS, terms[:, i, j].T, strict=True))
            for k, x in local.items():
                desc[name, k] = x
            for t, values in [('late', panel[:, 2:].mean(1)), *zip(LAGS, panel.transpose(1, 0, 2))]:
                for m, y in zip(METHODS, values.T, strict=True):
                    desc[name+' lag='+str(t), m] = y
            avg = {m: desc[name+' lag=late', m] for m in METHODS}
            pairs = ['KE', 'KR', 'KB', 'EB']
            steps = ['EB']
            if mode != 'high':
                pairs.append('HB')
                steps.append('HB')
                if mode == 'fall':
                    pairs.append('HM')
                    steps.append('HM')
                if p > 17:
                    pairs.append('MB')
                    steps.append('MB')
                if mode == 'fall' or p > 17:
                    pairs.append('BR')
            for m, n in pairs:
                primary[f'{name} loss_{m}_minus_{n}'] = avg[m]-avg[n]
            for m, n in steps:
                primary[f'{name} local_{m}_minus_{n}'] = local['local_'+m]-local['local_'+n]
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 4 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    results = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *results, rng_seed=247, count_repeats=True)
