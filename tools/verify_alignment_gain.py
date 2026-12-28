"""Reconstruct 215 with direct access to the previous raw value and dense predictions."""
from pathlib import Path

import numpy as np

if __package__:
    from .verify_value_dimension import history, unit_chain
    from .verify_innovation import correlation_column
    from .verify_panels import verify as compare
else:
    from verify_value_dimension import history, unit_chain
    from verify_innovation import correlation_column
    from verify_panels import verify as compare

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(923000, 931192)
DIMS = (4, 16, 64, 256)


def direct(mapping, values, noise, r):
    """Do not use the previous-state projection at any stage of the reference."""
    width = values.shape[-1]
    x = mapping.prediction @ values
    length = np.linalg.norm(x, axis=-1)
    if np.any(length[:, :, 1:] == 0.):
        raise ArithmeticError('expected nonzero predictions after the first write')
    axis = x/np.where(length == 0., 1., length)[..., None]
    w = (values*axis).sum(-1)
    a = np.zeros_like(w)
    a[..., 1:] = (values[..., :-1, :]*axis[..., 1:, :]).sum(-1)
    a = np.clip(a, -1., 1.)
    g = (width-1)*a/(2.+(width-3)*a*a)
    raw = np.stack([w, w/np.where(a == 0., np.inf, a), w*g, w*g[::-1]], -1)
    clipped = np.clip(raw, -1., 1.)
    # Expand E[w^2]-2r E[w]+r^2 before averaging the 191 noninitial writes.
    moment = (a*r)**2+(1.-a**2)*(1.-r**2)/(width-1)
    linear = a*r*r
    theory = np.stack([moment-2*linear+r*r, g*g*moment-2*g*linear+r*r], -1)
    proxies = np.concatenate([(clipped-r[:, None])**2, (raw[..., [0, 2]]-r[:, None])**2, theory,
                              abs(a)[..., None], (a < 0.)[..., None], abs(raw[..., 1:]) > 1.,
                              (length == 0.)[..., None]], -1)
    return proxies[:, :, 1:].mean((0, 2)), output_errors(mapping, values, noise, clipped)


def output_errors(mapping, values, noise, clipped):
    """Evaluate four proxy streams and one exact control using SVD readouts."""
    width = values.shape[-1]
    # One full-history coefficient column per method. Attach exact h as a fifth control.
    columns = correlation_column(np.moveaxis(clipped, -1, -2), 63)[..., 0].swapaxes(-1, -2)
    proposals = mapping.state @ columns[:, :, None]
    h = np.broadcast_to(mapping.cross, (*proposals.shape[:-1], 1))
    directions = np.concatenate([proposals, h], axis=-1)
    observed = mapping.state @ values[:, :, None]+.03*noise
    y = observed.swapaxes(-1, -2) @ directions
    size = np.linalg.norm(y, axis=-2, keepdims=True)
    amplitude = (directions**2).sum(-2, keepdims=True)/size
    e = y*np.minimum(1., amplitude)/size
    left, singular, right = np.linalg.svd(observed, full_matrices=False)
    power = singular**2
    weights = singular/(power+power.sum(-1, keepdims=True)/width)
    z = right.swapaxes(-1, -2) @ (weights[..., None]*(left.swapaxes(-1, -2) @ directions))
    z /= np.maximum(1., np.linalg.norm(z, axis=-2, keepdims=True))
    error = np.concatenate([e, z], -1)-values[:, :, None, 63, :, None]
    output = np.concatenate([(error**2).sum(-2), ((proposals-h)**2).sum(-2)], -1)
    return output.mean(0)


def trial(seeds, widths=DIMS):
    t = np.arange(192)
    pulse = (t > 63) & (t <= 123)
    r = np.where(pulse, -.6, .6)
    keys = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(r[j:0:-1])[::-1]
    matrices = [history(keys, rate, gram) for rate in (.5, 1.)]
    proxies, outputs = [], []
    for width in widths:
        values = np.stack([unit_chain(seeds, stream, width, r) for stream in (1, 2)])
        suffix = [] if width == 16 else [width]
        noise = np.array([[np.random.default_rng([seed, 197, stream, *suffix])
                           .standard_normal((4, 16, width)) for seed in seeds]
                          for stream in (3, 4)])/np.sqrt(width)
        results = [direct(m, values, noise, r) for m in matrices]
        proxies.append(np.stack([z[0] for z in results], 1))
        outputs.append(np.stack([z[1] for z in results], 1))
    return np.stack(proxies, 2), np.stack(outputs, 2)


def summaries(proxies, outputs):
    pfields = ('M_R M_I M_K M_X raw_R raw_K theory_R theory_K abs_alignment negative '
               'I_clipped K_clipped X_clipped missing').split()
    yfields = 'E_R E_I E_K E_X E_H Z_R Z_I Z_K Z_X Z_H Q_R Q_I Q_K Q_X'.split()
    contrasts, descriptive = {}, {}
    for i, beta in enumerate(('0.5', '1.0')):
        for j, width in enumerate(DIMS):
            prefix = f'beta={beta} p={width}'
            x = proxies[:, i, j]
            y = outputs[:, i, j]
            for k in (0, 1, 3):
                contrasts[prefix+' '+pfields[k]+'_minus_K'] = x[:, k]-x[:, 2]
            for k, m in ((10, 12), (0, 2), (3, 2), (2, 4), (5, 7), (8, 7), (7, 9)):
                label = yfields[k]+'_minus_'+yfields[m][-1]
                contrasts[prefix+' '+label] = (y[..., k]-y[..., m]).mean(-1)
            for k in (4, 5):
                contrasts[prefix+' '+pfields[k]+'_minus_theory'] = x[:, k]-x[:, k+2]
            for k, field in enumerate(pfields):
                descriptive[prefix+' writes', field] = x[:, k]
            for l, t in enumerate(('all', 1, 8, 32, 128)):
                block = y.mean(1) if not l else y[:, l-1]
                for k, field in enumerate(yfields):
                    descriptive[f'{prefix} lag={t}', field] = block[:, k]
    return contrasts, descriptive


def collect():
    batches = []
    for i in range(0, len(SEEDS), 32):
        batches.append(trial(SEEDS[i:i+32]))
        if len(batches) % 16 == 0:
            print(f'{i+32} reference seeds', flush=True)
    return tuple(np.concatenate(items) for items in zip(*batches, strict=True))


def verify(folder=ROOT, data=None):
    if data is None:
        data = collect()
    compare(folder / 'alignment_gain.csv', 215, SEEDS, *summaries(*data))


if __name__ == '__main__':
    verify()
