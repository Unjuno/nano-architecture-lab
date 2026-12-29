"""Verify 255 via analytic covariance factors and representative-vector outputs."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_probe_design import CONDITIONS, protected_prefix, resolve, streams
    from .verify_panels import verify
else:
    from verify_probe_design import CONDITIONS, protected_prefix, resolve, streams
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1294200, 1298296)


def sample(seed):
    """Draw the three signal-free measurements directly in aligned coordinates."""
    u, v, z = np.random.default_rng([seed, 255]).normal(size=(3, 128))
    estimates = []
    for w, c, h, r in CONDITIONS:
        p = r*(u @ u)/128.
        triple = []
        for s in (0, 1, -1):
            if s == 0:
                a, b, cross = c+h+.5*r, 2.*w+c+h+r, -c
            else:
                a, b, cross = c+h+.375*r, 2.*w+c+h+1.375*r, -s*c-.125*r
            q = np.sqrt(a)*v
            d = np.sqrt(b-cross*cross/a)*z-abs(cross)*v/np.sqrt(a)
            left, right = (q @ q)/128., (d @ d)/128.
            write = .5*(right-left-(1. if s else .5)*p)
            out = left+(.625 if s else .5)*p
            triple.append([write, out])
        estimates.append(triple)
    return np.asarray(estimates)


def trial(seeds):
    estimates = np.stack([sample(seed) for seed in seeds])
    panel = []
    controls = np.empty((len(seeds), 4, 7, 2))
    controls[:, :, :3] = estimates
    for i, mix in enumerate(CONDITIONS):
        controls[:, i, 3:5, 0] = estimates[:, i, :2, 0]
        controls[:, i, 3:5, 1] = sum(mix[1:])
        controls[:, i, 5:7, 0] = mix[0]
        controls[:, i, 5:7, 1] = estimates[:, i, :2, 1]
    for angle in (.93, .99):
        keys = streams(seeds, 0, angle)
        state, direction = protected_prefix(keys)
        for r in (-.6, .6):
            full = resolve(keys, state, direction, r, controls)
            panel.append(np.concatenate([full[..., :1, :], full[..., 3:, :]], axis=-2))
    return np.stack(panel, 1), estimates


def summaries(data, estimates):
    labels = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
    names = ('J', 'U', 'F', 'D', 'Uw', 'Fw', 'Uo', 'Fo')
    primary, desc = {}, {}
    for k, case in enumerate(labels):
        for j, level in enumerate(('0.50', '1.00')):
            for i, group in enumerate('LHPN'):
                tag = case+' sigma='+level+' '+group
                x = data[:, k, j, i]
                for m, name in enumerate(names):
                    for f, field in enumerate(('loss', 'gate', 'response')):
                        desc[tag+' '+name, field] = x[:, m, f]
                primary[tag+' F_minus_U'] = x[:, 2, 0]-x[:, 1, 0]
                if i != 3:
                    primary[tag+' D_minus_F'] = x[:, 3, 0]-x[:, 2, 0]
                primary[tag+' Fw_minus_Uw'] = x[:, 5, 0]-x[:, 4, 0]
                if i in (1, 3):
                    primary[tag+' Fo_minus_Uo'] = x[:, 7, 0]-x[:, 6, 0]
    for i, group in enumerate('LHPN'):
        w = .10 if i == 0 else .45
        for j, name in enumerate('UFD'):
            tag = group+' '+name
            a, b = estimates[:, i, j].T
            desc[tag, 'write'] = a
            desc[tag, 'read'] = b
            desc[tag, 'negative'] = a < 0.
            desc[tag, 'raw_write_mse'] = np.square(a-w)
            desc[tag, 'read_mse'] = np.square(b-1.+w)
            desc[tag, 'cross'] = (a-w)*(b-1.+w)
            desc[tag, 'raw_total_mse'] = np.square(a+b-1.)
            desc[tag, 'write_mse'] = np.square(np.where(a < 0., 0., a)-w)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*blocks, strict=True)))
    verify(folder/'read_schedule.csv', 255, SEEDS, *result, tolerance=1.e-8)
