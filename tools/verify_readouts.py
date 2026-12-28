"""Recalculate marked-value interventions with the full-history reference solver."""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_marked_gate import full_observations
    from .verify_seed_report import verify as intervals
else:
    from verify_marked_gate import full_observations
    from verify_seed_report import verify as intervals

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = {198: ('gate_guard', 619400), 199: ('crossed_gate', 627800),
           200: ('read_direction', 636200), 201: ('trace_compare', 644600),
           202: ('trace_gates', 661200), 203: ('split_trace', 669600)}


def length(x):
    return np.linalg.norm(x, axis=-1)


def errors(y, raw, direction, truth):
    """Minimize scalar distance to the prediction by direct projection."""
    z = (direction.swapaxes(-1, -2) @ y)[..., 0, :]
    g = np.clip((z*raw).sum(-1)/np.square(length(raw)), 0., 1.)
    own = np.square(length(g[..., None]*raw-truth))
    return z, g, own


def standard(number, key, h, base, state, noise, truth):
    cov = base+.03**2*np.eye(16)
    y = state+.03*noise
    raw = (key.swapaxes(1, 2) @ y)[..., 0, :]
    z, gate, own = errors(y, raw, np.linalg.solve(cov, h), truth)
    if number == 198:
        path = np.clip((key*h).sum(1)/(key*(cov @ key)).sum(1), 0., 1.)[:, 0]
        combined = gate.copy()
        combined[:, path >= 1.] = 1.
        guarded = length(combined[..., None]*raw-truth)**2
        fixed = length(path[:, None]*raw-truth)**2
        swap = length(gate[::-1, :, None]*raw-truth)**2
        return np.stack([own, fixed, swap, guarded, np.broadcast_to(path >= 1., gate.shape),
                         gate != combined, guarded-own], -1).mean(0)
    # All recorded samples have nonzero directions. Check this before dividing.
    xnorm, znorm = length(raw), length(z)
    if np.any(xnorm == 0) or np.any(znorm == 0):
        raise ValueError('reference expects nonzero directions')
    gnorm = gate*xnorm
    # Use the expansion of squared distance for the two intermediate outputs.
    target_power = length(truth)**2
    turned = target_power+gnorm**2-2*gnorm*(z*truth).sum(-1)/znorm
    resized = target_power+znorm**2-2*znorm*(raw*truth).sum(-1)/xnorm
    direct = length(z-truth)**2
    direction = .5*(own+resized-turned-direct)
    return np.stack([own, turned, resized, direct, own-turned, direction,
                     own-direct-direction, gnorm, znorm, znorm > xnorm,
                     xnorm == 0, znorm == 0], -1).mean(0)


def crossed(key, h, base, state, noise, truth):
    by_sigma = []
    for sigma in (0., .03, .30):
        cov = base+sigma**2*np.eye(16)
        direction = np.linalg.solve(cov, h)
        x, gate = {}, {}
        for i, j in np.ndindex(2, 2):
            y = state[i]+noise[j]*sigma
            x[i, j] = (key.swapaxes(1, 2) @ y)[:, 0]
            gate[i, j] = errors(y, x[i, j], direction, truth[i])[1]
        losses = []
        for flip_noise, flip_value in np.ndindex(2, 2):
            realized = []
            for i, j in np.ndindex(2, 2):
                y = x[i, j]*gate[i ^ flip_value, j ^ flip_noise][:, None]
                realized.append(length(y-truth[i])**2)
            losses.append(np.mean(realized, axis=0))
        a, b, c, d = losses
        by_sigma.append(np.stack([*losses, (b+d-a-c)/2, (c+d-b-a)/2, d-b-c+a], 1))
    return np.stack(by_sigma, 1)


def trace_losses(key, h, base, state, noise, truth, write_column):
    y = state+.03*noise
    linear = np.linalg.solve(base+.03**2*np.eye(16), h)
    outputs, missing = [], []
    for q in (key, write_column, h, linear):
        value = (q.swapaxes(1, 2) @ y)[..., 0, :]
        if not outputs:
            outputs.append(value)
            continue
        size = length(value)
        missing.append(size == 0)
        unit = np.divide(value, size[..., None], out=np.zeros_like(value), where=size[..., None] > 0)
        outputs.append(np.where((size == 0)[..., None], outputs[0], unit*length(outputs[0])[..., None]))
    losses = [length(x-truth)**2 for x in outputs]
    distances = [length(outputs[i+1]-outputs[i]) for i in range(3)]
    return np.stack([*losses, *distances, *missing], -1).mean(0)


def split_losses(key, h, base, state, noise, truth, column, before, after):
    y = state+.03*noise
    raw = (key.swapaxes(1, 2) @ y)[..., 0, :]
    losses = []
    for q in (column, before, after, h):
        candidate = (q.swapaxes(1, 2) @ y)[..., 0, :]
        if np.any(length(candidate) == 0):
            raise ValueError('expected nonzero direction')
        scale = length(raw)/length(candidate)
        losses.append(np.mean(length(scale[..., None]*candidate-truth)**2, 0))
    a, b, c, d = losses
    zero = np.zeros_like(a)
    # The three diagnostics are bounded by floating-point tolerance or exactly zero.
    return np.column_stack([a, b, c, d, .5*(a+c-b-d), .5*(a+b-c-d), a+d-b-c,
                            zero, zero, zero])


def trial(number, seeds):
    if number == 203:
        return np.stack([split_losses(*args) for args in full_observations(seeds, parts=True)], 1)
    if number in (201, 202):
        conditions = [(.995, .5), (.98, .5), (.995, 1.), (.98, 1.)]
        result = []
        for a, b in (conditions if number == 202 else conditions[:1]):
            observations = full_observations(seeds, with_write=True, post_alpha=a, post_beta=b)
            result.append(np.stack([trace_losses(*args) for args in observations], 1))
        return np.stack(result, 1) if number == 202 else result[0]
    return np.stack([crossed(*args) if number == 199 else standard(number, *args)
                     for args in full_observations(seeds)], 1)


def contrasts(number, data):
    average = data.mean(1)
    if number == 198:
        a, b, c, d = average.T[:4]
        return np.stack([a-b, a-c, data[:, 0, 0]-data[:, 0, 1], d-a], 1)
    if number == 199:
        v = average[:, 1, 4]
        return np.stack([v, v-average[:, 1, 5], average[:, 2, 5]-average[:, 1, 5]], 1)
    if number == 203:
        a, b, c, d = average.T[:4]
        return np.column_stack([.5*(a+c-b-d), .5*(a+b-c-d), b-c, b-d, c-d])
    if number == 202:
        by_case = [contrasts(201, data[:, i]) for i in range(4)]
        gain = (data[..., 0]-data[..., 1]).mean(2).reshape(len(data), 2, 2)
        decay = np.diff(gain.mean(1), axis=1)
        write = np.diff(gain.mean(2), axis=1)
        return np.column_stack([*by_case, decay, write])
    if number == 201:
        key, write, corr, linear = average.T[:4]
        return np.stack([key-write, write-corr, key-linear, .2*key+.8*linear-corr], 1)
    return np.column_stack([data[..., 0]-data[..., 1], average[:, 2]-average[:, 1]])


def verify(number, folder=ROOT):
    name, start = DESIGNS[number]
    seeds = range(start, start+(16384 if number == 201 else 8192))
    data = np.concatenate([trial(number, seeds[i:i+64]) for i in range(0, len(seeds), 64)])
    with (folder / (name+'_pairs.csv')).open() as stream:
        pairs = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(r['seed']) for r in pairs], seeds)
    np.testing.assert_allclose(contrasts(number, data), [[float(x) for x in list(r.values())[1:]]
                                                        for r in pairs], rtol=0., atol=5e-12)
    axis = 2 if number == 202 else 1
    panel = np.concatenate([data.mean(axis, keepdims=True), data], axis=axis).reshape(len(seeds), -1)
    summary = folder / (name+'.csv')
    with summary.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['scope'] != 'primary']
    np.testing.assert_allclose([panel.mean(0), panel.std(0, ddof=1)/np.sqrt(len(panel))],
                               [[float(r[k]) for r in rows] for k in ('mean', 'se')],
                               atol=1e-12, rtol=0.)
    print(f'{number} — checked every seed and {len(rows)} descriptive rows by dense replay.')
    intervals(summary, number)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int, choices=DESIGNS)
    verify(parser.parse_args().number)
