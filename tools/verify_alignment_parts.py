"""Check 222 by forming full-history maps, singular vectors and scalar crossed losses."""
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
SEEDS = range(1052300, 1060492)
DIMS = (4, 16, 64, 256)
FIELDS = 'R D L K r_length k_length r_component k_component angle size identity_error'.split()


def direct(mapping, v, noise):
    width = v.shape[-1]
    x = mapping.prediction @ v
    n = np.linalg.norm(x, axis=-1)
    axis = x/np.where(n > 0., n, 1.)[..., None]
    r = (axis*v).sum(-1)
    a = np.zeros_like(r)
    a[..., 1:] = (axis[..., 1:, :]*v[..., :-1, :]).sum(-1)
    a = a.clip(-1., 1.)
    k = r*(width-1)*a/(2.+(width-3)*a*a)
    products = correlation_column(np.stack([r, k], -2).clip(-1., 1.), 63)
    q = mapping.state @ products[..., 0].swapaxes(-1, -2)[:, :, None]
    y = mapping.state @ v[:, :, None]+.03*noise
    # Compute scalar loss from length and directional component, not crossed coordinates.
    base = y.swapaxes(-1, -2) @ q
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    penalty = (s*s).sum(-1, keepdims=True)/width
    z = vt.swapaxes(-1, -2) @ ((s/(s*s+penalty))[..., None]*(u.swapaxes(-1, -2) @ q))
    panel = []
    for mode, out in [('E', base), ('Z', z)]:
        norm = np.linalg.norm(out, axis=-2)
        component = (out*v[:, :, None, 63, :, None]).sum(-2)/norm
        magnitude = (q*q).sum(-2)/norm if mode == 'E' else norm
        sr, sk = np.minimum(magnitude, 1.).transpose(3, 0, 1, 2)
        pr, pk = np.moveaxis(component, -1, 0)
        rr, rk, kr, kk = [1.+length*(length-2.*projection) for length, projection in
                          [(sr, pr), (sr, pk), (sk, pr), (sk, pk)]]
        angle = (rr-rk+kr-kk)/2.
        radial = (rr-kr+rk-kk)/2.
        panel.append(np.stack([rr, rk, kr, kk, sr, sk, pr, pk, angle, radial,
                               np.zeros_like(sr)], -1).mean(0))
    return np.stack(panel, 1)


def trial(seeds, dims=DIMS):
    t = np.arange(192)
    pulse = (t > 63) & (t <= 123)
    r = np.where(pulse, -.6, .6)
    keys = unit_chain(seeds, 0, 16, np.where(pulse, .93, .98))
    gram = np.eye(192)
    for j in range(1, 192):
        gram[:j, j] = gram[j, :j] = np.cumprod(r[j:0:-1])[::-1]
    paths = [history(keys, b, gram) for b in (.5, 1.)]
    panels = []
    for p in dims:
        v = np.stack([unit_chain(seeds, j, p, r) for j in (1, 2)])
        suffix = [] if p == 16 else [p]
        noise = np.array([[np.random.default_rng([s, 197, j, *suffix]).normal(size=(4, 16, p))
                           for s in seeds] for j in (3, 4)])/np.sqrt(p)
        panels.append(np.stack([direct(m, v, noise) for m in paths], 1))
    return np.stack(panels, 2)


def summaries(data):
    primary, desc = {}, {}
    for i, b in enumerate(('0.5', '1.0')):
        for j, p in enumerate(DIMS):
            name = f'beta={b} p={p}'
            for k, method in enumerate('EZ'):
                tag = name+' '+method
                panel = data[:, i, j, k]
                for x, y in [(0, 3), (0, 1), (3, 1), (0, 2), (3, 2)]:
                    primary[f'{tag} {FIELDS[x]}_minus_{FIELDS[y]}'] = (panel[..., x]-panel[..., y]).mean(1)
                for m in (8, 9):
                    primary[tag+' '+FIELDS[m]] = panel[..., m].mean(1)
                for idx, lag in enumerate(('all', 1, 8, 32, 128)):
                    row = panel.mean(1) if idx == 0 else panel[:, idx-1]
                    for h, field in enumerate(FIELDS):
                        desc[f'{tag} lag={lag}', field] = row[:, h]
            shift = (data[:, i, j, 1]-data[:, i, j, 0]).mean(1)
            primary[name+' Z_minus_E R_minus_K'] = shift[:, 0]-shift[:, 3]
            primary[name+' Z_minus_E angle'] = shift[:, 8]
            primary[name+' Z_minus_E size'] = shift[:, 9]
    return primary, desc


def collect():
    blocks = []
    for j in range(0, len(SEEDS), 32):
        blocks.append(trial(SEEDS[j:j+32]))
        if len(blocks) % 16 == 0:
            print(j+32, 'reference seeds', flush=True)
    return np.concatenate(blocks)


def verify(folder=ROOT, data=None):
    compare(folder / 'alignment_parts.csv', 222, SEEDS,
            *summaries(collect() if data is None else data))


if __name__ == '__main__':
    verify()
