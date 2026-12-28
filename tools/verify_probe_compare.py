"""Check 225 in value coordinates, without retaining key-space probe codes."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_value_dimension import history, unit_chain
    from .verify_alignment_gain import output_errors
    from .verify_panels import verify
else:
    from verify_value_dimension import history, unit_chain
    from verify_alignment_gain import output_errors
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1077600, 1085792)
WIDTHS = (4, 16, 64, 256)
PROXIES = 'M_R M_K M_L M_G raw_L raw_G risk_L risk_G power_K power_L power_G clip_L clip_G'.split()
OUTPUTS = 'E_R E_K E_L E_G E_H Z_R Z_K Z_L Z_G Z_H Q_R Q_K Q_L Q_G'.split()


def direct(keys, mapping, values, noise, corr, after):
    # Full-history residuals are computed first. The state is a sum of those
    # residuals, scaled by powers of the retention rate.
    x = mapping.prediction @ values
    p = values.shape[-1]
    t = np.arange(192)
    beta = np.where(t < 63, .5, np.where(t == 63, 1., after))
    powers = .995**t
    raw = np.zeros((*values.shape[:-1], 4))
    align = np.zeros((*values.shape[:-1], 3))
    state = np.zeros((*values.shape[:2], 16, p))

    def inner(a, b):
        return np.sum(a*b, -1)

    for j in range(191):
        v, incoming = values[:, :, j], values[:, :, j+1]
        residual = (v-x[:, :, j])*(beta[j]/powers[j])
        state += keys[:, j, :, None]*residual[..., None, :]
        # Directly obtain S^T k from the full-history prediction identity.
        last = (1.-beta[j])*x[:, :, j]+beta[j]*v
        u = last/np.linalg.norm(last, axis=-1, keepdims=True)
        first = inner(v, u)[..., None]*u
        delta = v-first
        change = (delta[..., None, :] @ state.swapaxes(-1, -2)) @ state
        change = change[..., 0, :]*powers[j]**2
        second = change-inner(change, u)[..., None]*u
        size = np.linalg.norm(second, axis=-1)
        keep = (np.linalg.norm(delta, axis=-1) > 1e-12) & (size > 1e-12)
        second /= np.where(keep, size, np.inf)[..., None]
        both = first+inner(v, second)[..., None]*second
        axis = x[:, :, j+1]/np.linalg.norm(x[:, :, j+1], axis=-1, keepdims=True)
        raw[..., j+1, 0] = inner(axis, incoming)
        for k, direction in enumerate((axis*inner(axis, v)[..., None], first, both)):
            strength = inner(direction, direction).clip(0., 1.)
            align[..., j+1, k] = strength
            raw[..., j+1, k+1] = (p-1)*inner(incoming, direction)/(2.+(p-3)*strength)
    clipped = raw.clip(-1., 1.)
    losses = (clipped-corr[:, None])**2
    unbounded = (raw[..., 2:]-corr[:, None])**2
    a = np.sqrt(align[..., 1:])
    f = (p-1)*a/(2.+(p-3)*a*a)
    theory = (.6*(1.-f*a))**2+.64*f*f*(1.-a*a)/(p-1)
    x = np.concatenate([losses, unbounded, theory, align, np.abs(raw[..., 2:]) > 1.], -1)
    return x[:, :, 1:].mean((0, 2)), output_errors(mapping, values, noise, clipped)


def trial(seeds, widths=WIDTHS):
    t = np.arange(192)
    pulse = (t >= 64) & (t < 124)
    corr = np.where(pulse, -.6, .6)
    keys = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(corr[j:0:-1])[::-1]
    matrices = [(history(keys, rate, gram), rate) for rate in (.5, 1.)]
    proxies, outputs = [], []
    for width in widths:
        values = np.stack([unit_chain(seeds, stream, width, corr) for stream in (1, 2)])
        suffix = [] if width == 16 else [width]
        noise = np.array([[np.random.default_rng([seed, 197, stream, *suffix])
                           .standard_normal((4, 16, width)) for seed in seeds]
                          for stream in (3, 4)])/np.sqrt(width)
        results = [direct(keys, m, values, noise, corr, rate) for m, rate in matrices]
        proxies.append(np.stack([z[0] for z in results], 1))
        outputs.append(np.stack([z[1] for z in results], 1))
    return np.stack(proxies, 2), np.stack(outputs, 2)


def summaries(proxies, scores):
    primary, desc = {}, {}
    for i, rate in enumerate(('0.5', '1.0')):
        for j, dim in enumerate(WIDTHS):
            name = f'beta={rate} p={dim}'
            x = proxies[:, i, j]
            y = scores[:, i, j]
            for left, right in ((0, 2), (1, 2), (1, 3), (2, 3)):
                key = PROXIES[left]+'_minus_'+PROXIES[right][-1]
                primary[name+' '+key] = x[:, left]-x[:, right]
            for col in (4, 5):
                primary[name+' '+PROXIES[col]+'_minus_risk'] = x[:, col]-x[:, col+2]
            for lo, hi in ((12, 13), (0, 2), (1, 2), (2, 3), (3, 4),
                           (5, 7), (6, 7), (7, 8), (8, 9)):
                key = OUTPUTS[lo]+'_minus_'+OUTPUTS[hi][-1]
                primary[name+' '+key] = (y[..., lo]-y[..., hi]).mean(1)
            for idx, field in enumerate(PROXIES):
                desc[name+' writes', field] = x[:, idx]
            for lag, data in [('all', y.mean(1)), *zip((1, 8, 32, 128), y.transpose(1, 0, 2), strict=True)]:
                for idx, field in enumerate(OUTPUTS):
                    desc[name+f' lag={lag}', field] = data[:, idx]
    return primary, desc


def collect():
    samples = []
    for start in range(0, len(SEEDS), 32):
        samples.append(trial(SEEDS[start:start+32]))
        if len(samples) % 16 == 0:
            print(start+32, 'reference seeds', flush=True)
    return tuple(np.concatenate(items) for items in zip(*samples, strict=True))


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    verify(folder/'probe_compare.csv', 225, SEEDS, *summaries(*collect()), tolerance=1e-10)
