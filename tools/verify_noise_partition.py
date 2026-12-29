"""Rebuild 253 with full output vectors, linear constraints and response polynomials."""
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
SEEDS = range(1285800, 1289896)


def resolve(keys, mapping, baseline, correlation):
    n = len(keys)
    values = representative(np.r_[np.full(64, .6), np.full(128, correlation)])
    weights = np.r_[np.full(63, 6.), 0., np.ones(127)]/505.
    prior = .995*(mapping @ values[:-1])
    memory, last, protected = keys[:, :-1], keys[:, -1], keys[:, 63]
    errors = memory @ prior-values[:-1]
    pred = (last[:, None] @ prior)[:, 0]
    residual = values[-1]-pred
    g = np.sum(residual**2, 1)
    a = np.sum(pred**2, 1)
    b = pred @ values[-1]
    inner = (errors @ residual[..., None])[..., 0]

    # With both protected and latest responses fixed, the remaining
    # coordinates are ordinary least squares in a 14-dimensional basis.
    q = np.linalg.qr(np.stack([protected, last], axis=-1), mode='complete')[0]
    free = q[:, :, 2:]
    feasible = q[:, :, 1]/np.sum(q[:, :, 1]*last, 1, keepdims=True)
    design = memory @ free
    base = (memory @ feasible[..., None])[..., 0]
    wt = design.transpose(0, 2, 1)*weights
    correction = np.linalg.solve(wt @ design, wt @ np.stack((-inner, -base), axis=-1))
    constant, slope = (free @ correction).transpose(2, 0, 1)
    slope += feasible
    unscaled = (memory @ constant[..., None])[..., 0]
    basis = (memory @ slope[..., None])[..., 0]
    d = (basis*basis) @ weights
    c = -((basis*inner) @ weights)
    size = (unscaled*unscaled) @ weights
    np.testing.assert_allclose((basis*unscaled) @ weights, 0., atol=1.e-10, rtol=0.)

    def gate(t, w):
        clean = pred+t[:, None]*residual
        return np.clip((clean @ values[-1])/(np.sum(clean**2, 1)+w*t*t+1.-w), 0., 1.)

    def solve(w, *, both=False):
        energy = g+w
        responses = optimize(a, b, energy, d*energy, c/(d*energy), 1.-w)
        clipped, full = ((t, gate(t, w), 1./energy) for t in responses)
        return (full, clipped) if both else full

    def minimized(choice, w):
        t, y, factor = choice
        now = np.sum((y[:, None]*(pred+t[:, None]*residual)-values[-1])**2, 1)
        old = (g+w)*(d*t*t+size*factor*factor)-2.*(c*t+size*factor)
        return now+y*y*(1.-w+w*t*t)+old+1.-w

    # Maximize the lower bound over the convex combination of endpoint
    # regrets. Its derivative comes from the stored and observed noise costs.
    left, middle, right = (solve(w) for w in (0., .5, 1.))
    start, end = minimized(left, 0.), minimized(right, 1.)
    lo, hi = np.zeros(n), np.ones(n)
    for _ in range(42):
        theta = .5*(lo+hi)
        best = solve(theta)
        t, y, factor = best
        derivative = d*t*t+size*factor*factor+y*y*(t*t-1.)-1.-(end-start)
        lo, hi = np.where(derivative >= 0., theta, lo), np.where(derivative >= 0., hi, theta)
    lower = minimized(best, theta)-(1.-theta)*start-theta*end
    np.testing.assert_allclose(minimized(best, 0.)-start, lower, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(minimized(best, 1.)-end, lower, rtol=0., atol=1.e-9)
    raw = np.sum(last*baseline, 1)
    records = []
    for w in (0., .25, .5, .75, 1.):
        free_choice, restricted = solve(w, both=True)
        y0 = gate(raw, w)
        t0 = (c+y0*(1.-b)+y0*y0*(a-b))/((g+w)*(d+y0*y0))
        seq = (t0, y0, 1./(g+w))
        actions = (free_choice, restricted, seq, left, right, middle, best)
        response, output, inv = (np.stack(x, 1) for x in zip(*actions, strict=True))
        direction = constant[:, :, None]*inv[:, None]+slope[:, :, None]*response[:, None]
        np.testing.assert_allclose((protected[:, None] @ direction), 0., atol=1.e-9, rtol=0.)
        np.testing.assert_allclose((last[:, None] @ direction)[:, 0], response, atol=1.e-9, rtol=0.)
        read = pred[:, None]+response[..., None]*residual[:, None]
        now = (np.sum((output[..., None]*read-values[-1])**2, -1)
               +output**2*(1.-w+w*response**2))
        shift = memory @ direction
        impact = shift*(2.*inner[..., None]+shift*(g+w)[:, None, None])
        past = (np.sum(errors**2, -1)[..., None]+impact).transpose(0, 2, 1) @ weights+1.-w
        records.append(np.stack([now+past, now, past, output, response, response > 1.+1.e-9], -1))
    data = np.stack(records, 1)
    # Derivative of the profiled response cost at response 1 and gate .5.
    crossing = (c-g*d+.25*(1.-b))/(d+.25)
    interior = (crossing >= 0.) & (crossing <= 1.)
    check = np.clip(crossing, 0., 1.)
    fixed = np.ones(n), np.full(n, .5), 1./(g+check)
    gap = minimized(fixed, check)-minimized(solve(check), check)
    u = abs(data[:, :, 0, 4])
    side = crossing[:, None]-np.array([0., .25, .5, .75, 1.])
    count = ((abs(side) > 1.e-9) & (abs(u-1.) > 1.e-9) & (side*(u-1.) < 0.)).sum(1)
    diagnostics = [theta, lower, crossing, interior, np.where(interior, gap, 0.),
                   interior & (gap > 1.e-9), count, b, (data[:, :, 0, 4] <= 0.).sum(1)]
    return data, np.stack(diagnostics, 1)


def trial(seeds):
    groups = []
    for angle in (.93, .99):
        keys = streams(seeds, 0, angle)
        mapping, baseline = protected_prefix(keys)
        groups.extend(resolve(keys, mapping, baseline, r) for r in (-.6, .6))
    return tuple(np.stack(x, 1) for x in zip(*groups, strict=True))


def summaries(panel, checks):
    labels = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
    names = 'JCTRWME'
    fields = ('loss', 'latest', 'past', 'gate', 'response', 'above')
    primary, desc = {}, {}
    for k, case in enumerate(labels):
        data = panel[:, k]
        for i, level in enumerate(('0.00', '0.25', '0.50', '0.75', '1.00')):
            tag = case+' w='+level
            for m, mode in enumerate(names):
                for f, field in enumerate(fields):
                    desc[tag+' '+mode, field] = data[:, i, m, f]
            x = data[:, i, :, 0]
            primary[tag+' T_minus_J'] = x[:, 2]-x[:, 0]
            if i:
                primary[tag+' T_minus_R'] = x[:, 2]-x[:, 3]
            primary[tag+' T_minus_E'] = x[:, 2]-x[:, 6]
            primary[tag+' R_minus_W'] = x[:, 3]-x[:, 4]
            primary[tag+' response_minus_one'] = data[:, i, 0, 4]-1.
            for f, field in enumerate(fields[:3]):
                primary[tag+' '+field+'_C_minus_J'] = data[:, i, 1, f]-data[:, i, 0, f]
        for j, name in enumerate(('supporting', 'minimum_worst', 'crossing', 'in_range',
                                  'crossing_gap', 'uncertified', 'disagreements', 'prediction_dot', 'nonpositive')):
            desc[case, name] = checks[:, k, j]
        primary[case+' crossing_minus_half'] = checks[:, k, 2]-.5
        primary[case+' crossing_minus_one'] = checks[:, k, 2]-1.
        for m in (3, 4, 5):
            worst = (data[:, [0, -1], m, 0]-data[:, [0, -1], 0, 0]).max(1)
            desc[case+' '+names[m], 'worst'] = worst
            primary[case+' worst_'+names[m]+'_minus_E'] = worst-checks[:, k, 1]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*blocks, strict=True)))
    verify(folder/'noise_partition.csv', 253, SEEDS, *result, tolerance=1.e-8)
