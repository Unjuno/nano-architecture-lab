"""Experiment 214. Compare finite value dimensions with a conditional infinite-width limit."""
import sys
from typing import NamedTuple

import numpy as np

from correlated_power import chain
from empirical_read import bound, from_system, solve, system
from energy_read import compact_read
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from marked_read import MarkedMoments
from predicted_memory import CompactMemory
from seed_report import report
from single_trace import SingleTrace
from trace_gates import gate_schedule
from trace_read import dot, read

TEST = range(914600, 922792)
WIDTHS = (4, 16, 64, 256, 1024)
WRITES = (.5, 1.)
LIMIT_FIELDS = ('J_E', 'J_Z', 'J_C', 'proxy_bias_squared', 'predicted_power', 'identity_error')
FIELDS = ('E', 'Z', 'H', 'B', 'P', 'C', 'eta', 'moment_error', 'proxy_error',
          'Z_error_to_limit', 'E_clipped', 'Z_clipped', 'H_clipped', 'B_clipped',
          'P_clipped', 'missing')


class Reference(NamedTuple):
    moment: np.ndarray
    cross: np.ndarray
    proxy: np.ndarray
    linear: np.ndarray
    summary: np.ndarray


def quadratic(matrix, vector):
    return np.einsum('...i,...ij,...j->...', vector, matrix, vector)


def limiting_cosine(keys, covariance, previous, corr):
    """The clean forecast's limiting cosine with the incoming unit value (alpha > 0)."""
    variance = quadratic(covariance, keys)
    if (variance < -1e-12).any():
        raise ArithmeticError('negative limiting prediction energy')
    scale = np.sqrt(np.maximum(0., variance))
    ratio = np.divide(dot(keys, previous), scale, out=np.zeros_like(scale), where=scale > 0.)
    return corr*np.clip(ratio, -1., 1.)


def reference(moment, h, proxy):
    """All limiting errors rely on the true h even when their query uses a proxy."""
    linear = solve(moment, 0., h)
    power = quadratic(moment, proxy)
    scalar = np.divide(dot(proxy, proxy), power, out=np.zeros_like(power), where=power > 0.)

    def unit_ball(query):
        length = np.sqrt(np.maximum(0., quadratic(moment, query)))
        return query/np.maximum(1., length)[:, None]

    def risk(query):
        return 1.-2*dot(query, h)+quadratic(moment, query)

    empirical = unit_ball(solve(moment, 0., proxy))
    capped = unit_ball(proxy*scalar[:, None])
    je, jz, jc = (risk(q) for q in (capped, empirical, linear))
    err = np.abs(jz-jc-quadratic(moment, empirical-linear))
    if not (err <= 1e-10).all() or (np.minimum(np.minimum(je, jz), jc) < -1e-10).any():
        raise ArithmeticError('inconsistent limiting risk')
    panel = np.column_stack([je, jz, jc, dot(proxy-h, proxy-h), dot(linear, h), err])
    return Reference(moment, h, proxy, linear, panel)


def limits(keys, corr, alpha, beta):
    n, steps, d = keys.shape
    moments = MarkedMoments(n, d)
    trace = SingleTrace(n, d)
    panels = []
    for t in range(steps):
        k = keys[:, t]
        estimated = limiting_cosine(k, moments.cov, moments.current, corr[t])
        controls = dict(alpha=alpha[t], beta=beta[t], mark=t == MARK)
        trace.push(k, corr=estimated, **controls)
        moments.push(k, corr=corr[t], **controls)
        if t-MARK in LAGS:
            cov = .5*(moments.cov+moments.cov.swapaxes(1, 2))+SIGMA**2*np.eye(d)
            panels.append(reference(cov, moments.cross.copy(), trace.direction.copy()))
    return panels


def draw(seeds, corr, width, stream):
    def normal(index, shape):
        if width == DIM:
            return innovations(seeds, index, shape)
        return np.stack([np.random.default_rng([seed, 197, index, width]).normal(size=shape)
                         for seed in seeds])

    values = chain(normal(stream, (LENGTH, width)), np.broadcast_to(corr[1:], (len(seeds), LENGTH-1)))
    noise = normal(stream+2, (len(LAGS), DIM, width))/np.sqrt(width)
    return values, noise


def score(y, proxy, truth, ref):
    gram, penalty = system(y)
    e = compact_read(y, proxy)
    z = from_system(y, gram, penalty, proxy)
    h = from_system(y, gram, penalty, ref.cross)
    b = bound(read(y, solve(ref.moment, penalty, proxy)))
    p = bound(read(y, solve(ref.moment, 0., proxy)))
    c = read(y, ref.linear)
    outputs = (e.output, z.output, h.output, b.output, p.output, c)
    loss = [dot(out-truth, out-truth) for out in outputs]
    difference = gram-ref.moment
    relative_error = (difference**2).sum((1, 2))/(ref.moment**2).sum((1, 2))
    return np.column_stack([*loss, penalty, relative_error, dot(proxy-ref.proxy, proxy-ref.proxy),
                            (loss[1]-ref.summary[:, 1])**2, e.unit_limit, z.clipped, h.clipped,
                            b.clipped, p.clipped, e.absent])


def finite(keys, values, noise, alpha, beta, references):
    n, steps, d = keys.shape
    memory = CompactMemory(n, d, values.shape[-1])
    observations = []
    for t in range(steps):
        memory.write(keys[:, t], values[:, t], alpha=alpha[t], beta=beta[t], mark=t == MARK)
        if t-MARK in LAGS:
            j = len(observations)
            observations.append(score(memory.state+SIGMA*noise[:, j], memory.trace.direction,
                                      values[:, MARK], references[j]))
    return np.stack(observations, 1)


def trial(seeds, widths=WIDTHS):
    key, corr, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(key[1:], (len(seeds), LENGTH-1)))
    gates = [gate_schedule(.995, b) for b in WRITES]
    references = [limits(keys, corr, a, b) for a, b in gates]
    summary = np.stack([np.stack([item.summary for item in refs], 1) for refs in references], 1)
    panels = []
    for p in widths:
        scores = []
        for stream in (1, 2):
            values, noise = draw(seeds, corr, p, stream)
            scores.append(np.stack([finite(keys, values, noise, a, b, refs)
                                    for (a, b), refs in zip(gates, references, strict=True)], 1))
            del values, noise
        panels.append(np.mean(scores, 0))
    return np.stack(panels, 2), summary


def metrics(data, limits_table):
    if (data.shape[1:] != (len(WRITES), len(WIDTHS), len(LAGS), len(FIELDS))
            or limits_table.shape != (len(data), len(WRITES), len(LAGS), len(LIMIT_FIELDS))):
        raise ValueError('incomplete finite or limiting panel')
    primary, descriptive = {}, {}

    def save(panel, name, fields):
        for lag, rows in [('all', panel.mean(1)), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for field, col in zip(fields, rows.T, strict=True):
                descriptive[f'{name} lag={lag}', field] = col

    for i, beta in enumerate(WRITES):
        label = f'beta={beta:.1f}'
        je, jz, jc = limits_table[:, i].mean(1).T[:3]
        save(limits_table[:, i], label+' limit', LIMIT_FIELDS)
        diagnostics = []
        for j, width in enumerate(WIDTHS):
            name = label+f' p={width}'
            panel = data[:, i, j]
            e, z, h, b, p, c, _, dy, dq, dz = panel.mean(1).T[:10]
            for key, col in [('E_minus_Z', e-z), ('Z_minus_H', z-h), ('Z_minus_B', z-b),
                             ('B_minus_P', b-p), ('P_minus_C', p-c), ('Z_minus_C', z-c),
                             ('H_minus_C', h-c), ('C_minus_J_C', c-jc)]:
                primary[f'{name} {key}'] = col
            diagnostics.append((dy, dq, dz, z-c))
            save(panel, name, FIELDS)
        for key, low, high in zip(('moment_error', 'proxy_error', 'Z_error_to_limit', 'Z_minus_C'),
                                  diagnostics[0], diagnostics[-1], strict=True):
            primary[f'{label} p4_minus_p1024 {key}'] = low-high
        primary[label+' J_Z_minus_J_C'] = jz-jc
        primary[label+' J_E_minus_J_Z'] = je-jz
    return primary, descriptive


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 64):
        batches.append(trial(TEST[i:i+64]))
        if len(batches) % 8 == 0:
            print(f'{i+64} seeds', file=sys.stderr, flush=True)
    results, limit = [np.concatenate(x) for x in zip(*batches, strict=True)]
    print('maximum identity discrepancy', limit[..., -1].max(), file=sys.stderr)
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(results, limit), rng_seed=214, count_repeats=True)
