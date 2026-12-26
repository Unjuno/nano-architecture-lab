"""Position-dependent write strengths in the protected anchor's complement."""
import csv
import sys

import numpy as np

from lab import step


def moments(dim, rates):
    """Expected output power and target correlation for independent isotropic unit keys."""
    power = np.zeros_like(rates, dtype=float)
    signal = np.zeros_like(power)
    h = 0.  # Expected trace of the state Gram matrix divided by dimension.
    for i, b in enumerate(rates):
        c = 1 - 2*b/dim + 2*b*b/(dim*(dim+2))
        power[:i] = c * power[:i] + b*b * (h/(dim+2) + 1/dim)
        signal[:i] *= 1 - b/dim
        power[i] = (1-b)**2 * h + b*b
        signal[i] = b
        h = (1 - b*(2-b)/dim) * h + b*b/dim
    return power, signal


def gains(dim, rates, sigma=.03):
    power, signal = moments(dim, rates)
    gate = np.minimum(1., signal / (power + sigma**2))
    gate[-1] = 1.  # Preserve the latest read without output attenuation.
    return gate


def predict(dim, rates, sigma=.03, gate=1.):
    power, signal = moments(dim, rates)
    return 1 + (power + sigma**2) * gate**2 - 2 * signal * gate


def best_blocks(length, spacing, dim=15, sigma=.03):
    """Grid spacing in thousandths. Batch early rates to bound memory."""
    if length < 3 or length % 2 == 0:
        raise ValueError("two equal blocks require odd length >= 3")
    if spacing <= 0 or 500 % spacing:
        raise ValueError("spacing must divide 500")
    grid = np.arange(500, 1001, spacing) / 1000
    base = predict(dim, np.ones(length), sigma)
    feasible = 0
    best, minimum = None, np.inf
    for start in range(0, len(grid), 32):
        early, late = np.meshgrid(grid[start:start+32], grid, indexing='ij')
        blocks = np.repeat([early.ravel(), late.ravel()], length // 2, axis=0)
        rates = np.vstack((blocks, np.ones(early.size)))
        gate = gains(dim, rates, sigma)
        risks = predict(dim, rates, sigma, gate)
        valid = np.all(risks <= base[:, None] + 1e-12, axis=0)
        feasible += valid.sum()
        means = np.where(valid, risks.mean(0), np.inf)
        index = means.argmin()
        if means[index] < minimum:
            best, minimum = rates[:, index].copy(), means[index]
    return best, minimum, feasible


def schedules(length, dim=15):
    full = np.ones(length)
    grid = np.arange(50, 101) / 100
    uniform = min((b * full for b in grid), key=lambda x: predict(dim, x).mean())
    chosen = best_blocks(length, 10, dim)[0]
    fine = best_blocks(length, 1, dim)[0]
    return {'full': (full, full), 'uniform': (uniform, full),
            'output': (full, gains(dim, full)), 'blocks': (chosen, full),
            'combined': (chosen, gains(dim, chosen)),
            'fine': (fine, gains(dim, fine))}


def simulate(keys, rates, gate, sigma=.03):
    """Full anchor plus projected later writes, with one value basis per position."""
    keys = keys.copy()
    anchor = keys[:, :1]
    keys[:, 1:] -= (keys[:, 1:] * anchor).sum(-1, keepdims=True) * anchor
    keys[:, 1:] /= np.linalg.norm(keys[:, 1:], axis=-1, keepdims=True)
    batch, count, dim = keys.shape
    state = np.zeros((batch, dim, count))
    basis = np.eye(count)
    for i, beta in enumerate(np.r_[1., rates]):
        key = keys[:, i]
        state, _ = step(state, key, basis[i], key, beta=beta)
    gain = np.r_[1., gate]
    residual = gain[None, :, None] * (keys @ state) - basis
    return ((residual**2).sum(-1) + sigma**2 * gain**2).mean(0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['length', 'method', 'position', 'beta', 'gain', 'theory',
                     'observed', 'se', 'vs_full', 'vs_full_se', 'vs_output', 'vs_output_se'])
    for length in (7, 15):
        methods = schedules(length)
        samples = {name: [] for name in methods}
        for seed in range(27600, 27728):
            rng = np.random.default_rng([seed, length])
            keys = rng.normal(size=(256, length + 1, 16))
            keys /= np.linalg.norm(keys, axis=2, keepdims=True)
            for name, (rates, gate) in methods.items():
                samples[name].append(simulate(keys, rates, gate))
        values = {}
        for name, data in samples.items():
            scores = np.array(data)
            values[name] = np.column_stack((scores, scores[:, 1:].mean(1)))
        for name, (rates, gate) in methods.items():
            theory = predict(15, rates, gate=gate)
            targets = np.r_[.03**2, theory, theory.mean()]
            for i, target in enumerate(targets):
                stats = [target]
                for group in (values[name], values[name] - values['full'],
                              values[name] - values['output']):
                    x = group[:, i]
                    stats.extend((x.mean(), x.std(ddof=1) / np.sqrt(len(x))))
                pos = ['anchor', *range(1, length + 1), 'mean'][i]
                beta = [1., *rates, ''][i]
                gain = [1., *gate, ''][i]
                writer.writerow([length, name, pos, beta, gain,
                                 *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
