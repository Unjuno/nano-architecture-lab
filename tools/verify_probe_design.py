"""Verify 254 using source-noise differences, representative values and KKT solves."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_dated_rank import representative, streams
    from .verify_joint_terminal import optimize
    from .verify_noise_regret import protected_prefix
    from .verify_panels import verify
else:
    from verify_dated_rank import representative, streams
    from verify_joint_terminal import optimize
    from verify_noise_regret import protected_prefix
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1290000, 1294096)
CONDITIONS = ((.1, .1, 0., .8), (.45, .1, .35, .1), (.45, .45, 0., .1), (.45, 0., 0., .55))


def sample(seed):
    """Expand the three orthogonal contrasts directly in the nine independent sources."""
    source = np.random.default_rng([seed, 254]).normal(size=(9, 128))
    estimates = []
    for w, c, h, r in CONDITIONS:
        x, y, z, u, v, a, b, d, e = source*np.sqrt([w, w, c, h, h, r, r, r, r])[:, None]
        def energy(f):
            return (f @ f)/128.
        within = energy(a-b)+energy(d-e)
        same_read = within/4.
        same_write = .5*(energy(x-y+u-v+.5*(a+b-d-e))-same_read)
        between = energy(u-v+.5*(a+b-d-e))
        twice = energy(2.*z+u+v+.5*(a+b+d+e))
        both_write = .5*(energy(x-y+.5*(a-b-d+e))-between)
        both_read = .25*(twice+3.*between)
        unbalanced_read = .25*(energy(a-b)+energy(2.*(z+v)+d+e))
        unbalanced_write = .5*(energy(x-y+z+u+.5*(a+b-d+e))-unbalanced_read)
        estimates.append([[same_write, same_read], [both_write, both_read],
                          [unbalanced_write, unbalanced_read]])
    return np.array(estimates)


def resolve(keys, mapping, baseline, corr, estimates, *, conditions=CONDITIONS):
    n = len(keys)
    values = representative(np.r_[np.full(64, .6), np.full(128, corr)])
    prior = .995*(mapping @ values[:-1])
    old, new = keys[:, :-1], keys[:, -1]
    error = old @ prior-values[:-1]
    prediction = (new[:, None] @ prior)[:, 0]
    residual = values[-1]-prediction
    a = np.sum(prediction**2, 1)
    b = prediction @ values[-1]
    g = np.sum(residual**2, 1)
    weights = np.r_[np.full(63, 6.), 0., np.ones(127)]/505.
    inner = (error @ residual[..., None])[..., 0]
    # Fix both linear constraints and solve for the response basis and
    # unscaled intercept, before adding independent residual noise.
    system = np.zeros((n, 18, 18))
    system[:, :16, :16] = old.transpose(0, 2, 1) @ (old*weights[None, :, None])
    system[:, :16, 16] = system[:, 16, :16] = keys[:, 63]
    system[:, :16, 17] = system[:, 17, :16] = new
    rhs = np.zeros((n, 18, 2))
    rhs[:, :16, 0] = -(old.transpose(0, 2, 1) @ (inner*weights)[..., None])[..., 0]
    rhs[:, 17, 1] = 1.
    basis = np.linalg.solve(system, rhs)[:, :16]
    slope = (old @ basis)[:, :, 1]
    weight = (slope*slope) @ weights
    center = -((slope*inner) @ weights)/weight
    raw = np.sum(baseline*new, 1)

    def gate(t, stored, read):
        z = prediction+t[:, None]*residual
        return np.clip((z @ values[-1])/(np.sum(z*z, 1)+stored*t*t+read), 0., 1.)

    def choice(stored, read):
        energy = g+stored
        t = optimize(a, b, energy, weight*energy, center/energy, read)[1]
        return t, gate(t, stored, read), 1./energy

    levels = []
    for total in (.25, 1.):
        middle = choice(.275*total, .725*total)
        groups = []
        for i, source in enumerate(conditions):
            w = source[0]*total
            r = total-w
            y = gate(raw, w, r)
            t = (weight*center+y*(1.-b)+y*y*(a-b))/((g+w)*(weight+y*y))
            options = [choice(w, r), (t, y, 1./(g+w)), middle]
            for j in range(estimates.shape[2]):
                stored, read = (total*estimates[:, i, j]).T
                options.append(choice(np.maximum(0., stored), read))
            response, output, inv = (np.stack(x, 1) for x in zip(*options, strict=True))
            direction = basis[:, :, 0, None]*inv[:, None]+basis[:, :, 1, None]*response[:, None]
            np.testing.assert_allclose(keys[:, 63, None] @ direction, 0., atol=1.e-9, rtol=0.)
            np.testing.assert_allclose((new[:, None] @ direction)[:, 0], response, atol=1.e-9, rtol=0.)
            reads = prediction[:, None]+response[..., None]*residual[:, None]
            now = (np.sum((output[..., None]*reads-values[-1])**2, -1)
                   +output**2*(w*response**2+r))
            shift = old @ direction
            change = shift*(2.*inner[..., None]+shift*(g+w)[:, None, None])
            past = (np.sum(error**2, -1)[..., None]+change).transpose(0, 2, 1) @ weights+r
            groups.append(np.stack((now+past, output, response), -1))
        levels.append(np.stack(groups, 1))
    return np.stack(levels, 1)


def trial(seeds):
    estimates = np.array([sample(s) for s in seeds])
    data = []
    for angle in (.93, .99):
        keys = streams(seeds, 0, angle)
        state, direction = protected_prefix(keys)
        data.extend(resolve(keys, state, direction, r, estimates) for r in (-.6, .6))
    return np.stack(data, 1), estimates


def summaries(data, estimates):
    labels = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
    names = 'JTMSBU'
    primary, desc = {}, {}
    for k, case in enumerate(labels):
        for j, level in enumerate(('0.50', '1.00')):
            base = case+' sigma='+level
            x = data[:, k, j]
            for g, group in enumerate('LHPN'):
                tag = base+' '+group
                for m, name in enumerate(names):
                    for f, field in enumerate(('loss', 'gate', 'response')):
                        desc[tag+' '+name, field] = x[:, g, m, f]
                for z in (3, 4, 1):
                    primary[tag+' '+names[z]+'_minus_U'] = x[:, g, z, 0]-x[:, g, 5, 0]
                if g < 2:
                    primary[tag+' T_minus_J'] = x[:, g, 1, 0]-x[:, g, 0, 0]
            mean = .5*(x[:, 0, :, 0]+x[:, 1, :, 0])
            primary[base+' pair_B_minus_M'] = mean[:, 4]-mean[:, 2]
            primary[base+' pair_M_minus_U'] = mean[:, 2]-mean[:, 5]
            primary[base+' interaction'] = ((x[:, 1, 4, 0]-x[:, 2, 4, 0])
                                             -(x[:, 1, 5, 0]-x[:, 2, 5, 0]))
    for i, group in enumerate('LHPN'):
        w = .10 if i == 0 else .45
        for j, name in enumerate('SBU'):
            tag = group+' '+name
            a, b = estimates[:, i, j].T
            desc[tag, 'write'] = a
            desc[tag, 'read'] = b
            desc[tag, 'negative'] = a < 0.
            desc[tag, 'write_mse'] = np.square(np.where(a < 0., 0., a)-w)
            desc[tag, 'read_mse'] = np.square(b-1.+w)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*blocks, strict=True)))
    verify(folder/'probe_design.csv', 254, SEEDS, *result, tolerance=1.e-8)
