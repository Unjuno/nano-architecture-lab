"""Check 250 by eliminating the gate and optimizing the key response instead."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_dated_rank import full_history, representative, solve, streams, truncate
    from .verify_panels import verify
else:
    from verify_dated_rank import full_history, representative, solve, streams, truncate
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1273200, 1277296)


def optimize(a, b, g, weight, center, variance):
    """Rows are independent. Each query after the write is u + t(v-u)."""
    k, p = b-a, 1.-b
    u = a+variance
    # For interior gates the latest loss is 1 - (b+p*t)^2/(u+2k*t+g*t^2).
    square = np.stack([u*u, 4*k*u, 2*g*u+4*k*k, 4*k*g, g*g], -1)
    coef = np.zeros((len(a), 6))
    coef[:, 1:] = weight[:, None]*square
    coef[:, :-1] -= (center*weight)[:, None]*square
    m0, m1 = p*u-k*b, p*k-g*b
    coef[:, :3] -= np.stack([b*m0, p*m0+b*m1, p*m1], -1)
    # Include gate=0, gate=1 and both boundaries on the constrained response.
    check = np.zeros((9, len(a)))
    check[0] = center
    check[1] = (weight*center+g)/(weight+g)
    check[2] = 1.
    for dest, row in zip(check[4:].T, coef, strict=True):
        roots = np.roots(row[::-1])
        dest[:] = roots.real
    den = u+check*(2.*k+g*check)
    num = b+p*check
    y = np.clip(num/den, 0., 1.)
    loss = weight*(check-center)**2+1.+y*(den*y-2.*num)
    bounded = np.where((check >= 0.) & (check <= 1.), loss, np.inf)
    return tuple(check[values.argmin(0), np.arange(len(a))] for values in (bounded, loss))


def resolve(keys, mapping, values, reference, weights):
    n = len(keys)
    prior = .995*(mapping @ values[:-1])
    old, fresh = keys[:, :-1], keys[:, -1]
    errors = old @ prior-values[:-1]
    pred = (fresh[:, None] @ prior)[:, 0]
    e = values[-1]-pred
    g = np.sum(e*e, 1)
    a = np.sum(pred**2, 1)
    b = pred @ values[-1]
    inner = (errors @ e[..., None])[..., 0]
    c = (old.transpose(0, 2, 1) @ (inner*weights)[..., None])[..., 0]
    # Solve the two-constraint KKT system to obtain the intercept and slope
    # of the minimum past error direction when k^T z = t.
    system = np.zeros((n, 18, 18))
    system[:, :16, :16] = old.transpose(0, 2, 1) @ (old*weights[None, :, None])
    system[:, :16, 16] = system[:, 16, :16] = keys[:, 63]
    system[:, :16, 17] = system[:, 17, :16] = fresh
    rhs = np.zeros((n, 18, 2))
    rhs[:, :16, 0] = -c/g[:, None]
    rhs[:, 17, 1] = 1.
    basis = np.linalg.solve(system, rhs)[:, :16]
    offsets, directions = (old @ basis).transpose(2, 0, 1)
    weight = g*((directions**2) @ weights)
    center = -((directions*(inner+g[:, None]*offsets)) @ weights)/weight
    first = (weight*center+g)/(weight+g)
    raw = np.sum(fresh*reference, 1)
    base = np.sum(errors**2, -1)
    cells = []
    for noise in (0., .09, 1.):
        def gate(response):
            y = pred+response[..., None]*e
            return np.clip((y @ values[-1])/(np.sum(y*y, -1)+noise), 0., 1.)

        fixed = gate(raw)
        reverse = (weight*center+fixed*((1.-b)+fixed*(a-b)))/(weight+fixed**2*g)
        limited, optimal = optimize(a, b, g, weight, center, noise)
        t = np.stack([first, first, reverse, limited, optimal])
        z = basis[:, :, 0]+t[..., None]*basis[:, :, 1]
        z = np.concatenate([reference[None], reference[None], z], 0)
        response = np.sum(fresh*z, -1)
        out = gate(response)
        out[[0, 2]] = 1.
        out[4] = fixed
        readout = out[..., None]*(pred+response[..., None]*e)
        current = np.sum((readout-values[-1])**2, -1)+noise*out**2
        shift = (old @ z[..., None])[..., 0]
        past = (base+shift*(2.*inner+shift*g[:, None])) @ weights+noise
        np.testing.assert_allclose(np.sum(keys[:, 63]*z, -1), 0., rtol=0., atol=1.e-10)
        cells.append(np.stack([past+current, current, past, out, response, np.sum(z*z, -1)], -1))
    return np.stack(cells, 2).transpose(1, 2, 0, 3)


def evaluate(keys):
    start, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    mapping = np.repeat(start[:, None], 2, axis=1)
    repeated = np.r_[np.full(63, 6.), 0., np.ones(127)]
    low = np.zeros((len(keys), 16, 16))
    for t in range(63):
        row = keys[:, t, :, None]
        low = truncate(low+6.*row @ row.swapaxes(1, 2), 8)
    for t in range(64, 192):
        k = keys[:, t]
        mass = repeated[:t]
        past = keys[:, :t]
        full = past.transpose(0, 2, 1) @ (past*mass[None, :, None])
        cost = .75*np.stack([full, low], 1)/mass.sum()+np.eye(16)/64.
        z = solve(k.repeat(2, 0), keys[:, 63].repeat(2, 0), cost.reshape(-1, 16, 16))
        z = z.reshape(-1, 2, 16)
        if t == 191:
            break
        prior = .995*(mapping-z[..., None]*(k[:, None, None] @ mapping))
        mapping = np.concatenate([prior, z[..., None]], -1)
        low = truncate(low+k[..., None]*k[:, None], 8)
    rows = []
    for r in (-.6, .6):
        v = representative(np.r_[np.full(64, .6), np.full(128, r)])
        panels = [resolve(keys, mapping[:, j], v, z[:, j], repeated/505.) for j in range(2)]
        rows.append(np.stack(panels, 1))
    return np.stack(rows, 1)


def trial(seeds):
    return np.concatenate([evaluate(streams(seeds, 0, a)) for a in (.93, .99)], 1)


def summaries(x):
    names = 'ROWSTCJ'
    fields = ('loss', 'new', 'past', 'gate', 'response', 'length2')
    widths = ['0.00', '0.30', '1.00']
    pairs = [(0, 1), (1, 2), (3, 4), (3, 6), (4, 6), (3, 5), (5, 6)]
    result, desc = {}, {}
    for i, tag in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        for j, path in enumerate(('A', 'B')):
            common = tag+' '+path
            for u, sigma in enumerate(widths):
                scope = common+' sigma='+sigma
                cell = x[:, i, j, u]
                for k, mode in enumerate(names):
                    for t, field in enumerate(fields):
                        desc[scope+' '+mode, field] = cell[:, k, t]
                desc[scope, 'J_above'] = cell[:, 6, 4] > 1.+1.e-8
                desc[scope, 'C_full'] = abs(cell[:, 5, 4]-1.) <= 1.e-8
                desc[scope, 'J_open'] = cell[:, 6, 3] >= 1.-1.e-8
                error = cell[:, :, 0]
                if u == 0:
                    result[common+' R_minus_W'] = error[:, 0]-error[:, 2]
                else:
                    for a, b in pairs:
                        result[scope+' '+names[a]+'_minus_'+names[b]] = error[:, a]-error[:, b]
                    result[scope+' interaction'] = (error[:, 0]-error[:, 2])-(error[:, 1]-error[:, 6])
                    result[scope+' over80'] = error[:, 5]-.2*error[:, 6]-.8*error[:, 3]
                    result[scope+' new_C_minus_J'] = cell[:, 5, 1]-cell[:, 6, 1]
                    result[scope+' past_C_minus_J'] = cell[:, 5, 2]-cell[:, 6, 2]
                    result[scope+' response_minus_one'] = cell[:, 6, 4]-1.
                if u != 1:
                    _, latest, past, y, _, _ = x[:, i, j, 1, 6].T
                    diff = (-.09, 0., .91)[u]
                    fixed = (latest+diff*y*y)+(past+diff)
                    desc[scope, 'frozen'] = fixed
                    result[scope+' V_minus_S'] = fixed-error[:, 3]
                    result[scope+' V_minus_J'] = fixed-error[:, 6]
        for u, sigma in enumerate(widths):
            for k in ((0, 2) if u == 0 else (1, 5, 6)):
                result[f'{tag} sigma={sigma} {names[k]}_A_minus_B'] = (
                    x[:, i, 0, u, k, 0]-x[:, i, 1, u, k, 0])
    return result, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    verify(folder/'joint_terminal.csv', 250, SEEDS, *summaries(np.concatenate(blocks)), tolerance=1.e-8)
