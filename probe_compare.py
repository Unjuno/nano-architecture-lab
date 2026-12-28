"""Experiment 225. Use the preceding key instead of the next key to build a probe."""
import sys

import numpy as np

from aligned_cosine import measurements, projected_value
from alignment_gain import output_score
from correlated_power import chain
from lab import write_with_prediction
from marked_gate import DIM, LAGS, LENGTH, MARK, SIGMA, innovations, schedules
from previous_probe import probes
from seed_report import report
from single_trace import SingleTrace
from trace_gates import gate_schedule
from trace_read import dot, read
from value_dimension import draw

TEST = range(1077600, 1085792)
WIDTHS = (4, 16, 64, 256)
RATES = (.5, 1.)
METHODS = ('R', 'K', 'L', 'G', 'H')
PROXIES = ('M_R', 'M_K', 'M_L', 'M_G', 'raw_L', 'raw_G', 'risk_L', 'risk_G',
           'power_K', 'power_L', 'power_G', 'clip_L', 'clip_G')
OUTPUTS = (*(f'{mode}_{method}' for mode in 'EZ' for method in METHODS),
           *(f'Q_{method}' for method in METHODS[:-1]))


def risk(power, width, r):
    """Pre-clip expected squared error when the squared alignment equals power."""
    x = (1.-power)/(width-1)
    return (4.*x*x*r*r+power*x*(1.-r*r))/(power+2.*x)**2


def proxy_scores(raw, power, width, r):
    score = (raw[..., 2:]-r)**2
    bounded = (np.clip(raw, -1., 1.)-r)**2
    theory = risk(power[..., 1:], width, r)
    if not (theory[..., 1] <= theory[..., 0]+1.e-12).all():
        raise ArithmeticError('residual refinement increased the theoretical risk')
    return np.concatenate([bounded, score, theory, power, np.abs(raw[..., 2:]) > 1.], -1).mean(0)


def replay(keys, values, noise, r, alpha, beta):
    n, steps, d = keys.shape
    width = values.shape[-1]
    state = np.zeros((2, n, d, width))
    trace = SingleTrace(2*n*len(METHODS), d)
    errors = []
    diagnostics = np.zeros((n, len(PROXIES)))
    worst = 0.
    for t in range(steps):
        key = np.tile(keys[:, t], (2, 1, 1))
        value = values[:, :, t]
        if t:
            pair = read(state[..., None, :, :], code)
            inner = dot(pair, value[..., None, :])
        state, prediction = write_with_prediction(state.reshape(2*n, d, width),
                                                  key.reshape(2*n, d), value.reshape(2*n, width),
                                                  alpha=alpha[t], beta=beta[t])
        prediction = prediction.reshape(2, n, width)
        state = state.reshape(2, n, d, width)
        if t:
            w, a, g, _ = measurements(value, prediction, key, prior, alpha[t])
            raw = np.concatenate([w[..., None], (w*g)[..., None], inner], -1)
            power = np.concatenate([(a*a)[..., None], a2], -1)
            diagnostics += proxy_scores(raw, power, width, r[t])
            if beta[t-1] == 1.:
                worst = max(worst, np.max(abs(inner-r[t])))
            estimates = np.concatenate([np.clip(raw, -1., 1.), np.full((2, n, 1), r[t])], -1)
        else:
            estimates = np.zeros((2, n, len(METHODS)))
        if t+1 < steps:
            prior = projected_value(state, value)
            last, improved = probes(state, key, value)
            code = np.stack([last.code, improved.code], -2)
            a2 = np.stack([last.alignment_squared, improved.alignment_squared], -1)
        all_keys = np.broadcast_to(key[:, :, None], (2, n, len(METHODS), d))
        trace.push(all_keys.reshape(-1, d), alpha=alpha[t], beta=beta[t],
                   corr=estimates.ravel(), mark=t == MARK)
        if t-MARK in LAGS:
            q = trace.direction.reshape(2, n, len(METHODS), d)
            y = state+SIGMA*noise[:, :, len(errors)]
            errors.append(output_score(y, q, values[:, :, MARK]))
    if not worst <= 1e-10:
        raise ArithmeticError('a full write failed to recover the next inner product')
    return diagnostics/(steps-1), np.stack(errors, 1), worst


def trial(seeds, widths=WIDTHS):
    k, r, _, _ = schedules()
    keys = chain(innovations(seeds, 0, (LENGTH, DIM)), np.broadcast_to(k[1:], (len(seeds), LENGTH-1)))
    proxies, scores, worst = [], [], 0.
    for p in widths:
        samples = [draw(seeds, r, p, stream) for stream in (1, 2)]
        v, noise = [np.stack(both) for both in zip(*samples, strict=True)]
        pairs = [replay(keys, v, noise, r, *gate_schedule(.995, rate)) for rate in RATES]
        proxies.append(np.stack([x[0] for x in pairs], 1))
        scores.append(np.stack([x[1] for x in pairs], 1))
        worst = max(worst, *(x[-1] for x in pairs))
    return np.stack(proxies, 2), np.stack(scores, 2), worst


def metrics(proxies, scores):
    if (proxies.shape[1:] != (len(RATES), len(WIDTHS), len(PROXIES))
            or scores.shape != (*proxies.shape[:3], len(LAGS), len(OUTPUTS))):
        raise ValueError('incomplete probe comparison')
    primary, desc = {}, {}
    for i, rate in enumerate(RATES):
        for j, width in enumerate(WIDTHS):
            label = f'beta={rate:.1f} p={width}'
            x = dict(zip(PROXIES, proxies[:, i, j].T, strict=True))
            panel = scores[:, i, j]
            avg = panel.mean(1)
            y = dict(zip(OUTPUTS, avg.T, strict=True))
            for l, h in [('R', 'L'), ('K', 'L'), ('K', 'G'), ('L', 'G')]:
                primary[f'{label} M_{l}_minus_{h}'] = x['M_'+l]-x['M_'+h]
            for method in 'LG':
                primary[f'{label} raw_{method}_minus_risk'] = x['raw_'+method]-x['risk_'+method]
            primary[label+' Q_L_minus_G'] = y['Q_L']-y['Q_G']
            for mode in 'EZ':
                for l, h in [('R', 'L'), ('K', 'L'), ('L', 'G'), ('G', 'H')]:
                    primary[f'{label} {mode}_{l}_minus_{h}'] = y[mode+'_'+l]-y[mode+'_'+h]
            for field, values in x.items():
                desc[label+' writes', field] = values
            for t, rows in [('all', avg), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
                for name, values in zip(OUTPUTS, rows.T, strict=True):
                    desc[label+f' lag={t}', name] = values
    return primary, desc


if __name__ == '__main__':
    blocks = []
    for start in range(0, len(TEST), 64):
        blocks.append(trial(TEST[start:start+64]))
        if len(blocks) % 8 == 0:
            print(start+64, 'seeds', file=sys.stderr, flush=True)
    data = [np.concatenate([x[i] for x in blocks]) for i in (0, 1)]
    print('maximum full-write discrepancy', max(x[-1] for x in blocks), file=sys.stderr)
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(*data), rng_seed=225, count_repeats=True)
