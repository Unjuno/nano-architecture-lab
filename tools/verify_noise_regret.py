"""Check 251 by solving for the response, with an interior lower bound for minimax regret."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_dated_rank import full_history, representative, solve, streams, truncate
    from .verify_joint_terminal import optimize
    from .verify_panels import verify
else:
    from verify_dated_rank import full_history, representative, solve, streams, truncate
    from verify_joint_terminal import optimize
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1277400, 1281496)
WIDTHS = (.1, .3, .6, 1., 2.)


def policies(variance, estimates, write, gate, reverse, optimum, minimax):
    small, large = estimates.T
    fixed = write(1.)
    response = fixed, gate(fixed, variance)
    return (response, (write(reverse), reverse), optimum(variance),
            optimum(.09), optimum(.545), minimax, optimum(small),
            optimum(np.clip(small, .09, 1.)), optimum(large))


def resolve(keys, mapping, raw, estimates, corr, *, widths=WIDTHS, bounds=(.09, 1.), select=policies):
    """Use actual representative output vectors to score all selected responses."""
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
    c = (old.transpose(0, 2, 1) @ (inner*weights)[..., None])[..., 0]
    # Under two linear constraints, the best direction is affine in the response.
    system = np.zeros((n, 18, 18))
    system[:, :16, :16] = old.transpose(0, 2, 1) @ (old*weights[None, :, None])
    system[:, :16, 16] = system[:, 16, :16] = keys[:, 63]
    system[:, :16, 17] = system[:, 17, :16] = new
    rhs = np.zeros((n, 18, 2))
    rhs[:, :16, 0] = -c/g[:, None]
    rhs[:, 17, 1] = 1.
    basis = np.linalg.solve(system, rhs)[:, :16]
    u, v = (old @ basis).transpose(2, 0, 1)
    weight = g*((v*v) @ weights)
    center = -((v*(inner+g[:, None]*u)) @ weights)/weight

    def write(y):
        return (weight*center+y*((1.-b)+y*(a-b)))/(weight+y*y*g)

    def gate(t, variance):
        z = prediction+t[:, None]*residual
        return np.clip((z @ values[-1])/(np.sum(z*z, 1)+variance), 0., 1.)

    def optimum(variance):
        t = optimize(a, b, g, weight, center, variance)[1]
        return t, gate(t, variance)

    def cost(t, y, variance):
        q = y[:, None]*(prediction+t[:, None]*residual)-values[-1]
        return np.sum(q*q, 1)+variance*y*y+weight*(t-center)**2

    # Equalize endpoint regret. Certify the lower bound at the supporting
    # variance instead of enumerating gate polynomials from the main solution.
    left, right = bounds
    low, high = optimum(left), optimum(right)
    bottom = cost(*low, left)
    top = cost(*high, right)
    y = np.sqrt((top-bottom)/(right-left))
    t = write(y)
    reading = prediction+t[:, None]*residual
    supporting = (reading @ values[-1])/y-np.sum(reading**2, axis=1)
    if not ((y > 0.) & (y < 1.) & (supporting >= left) & (supporting <= right)).all():
        raise ArithmeticError('no interior minimax certificate for this seed')
    lower = cost(*optimum(supporting), supporting)-bottom-(supporting-left)*y*y
    np.testing.assert_allclose(cost(t, y, left)-bottom, lower, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(cost(t, y, right)-top, lower, rtol=0., atol=1.e-9)
    minimax = t, y
    unconstrained = np.sum(new*raw, axis=1)
    parts = []
    for index, scale in enumerate(widths):
        variance = scale**2
        reverse = gate(unconstrained, variance)
        modes = select(variance, estimates[:, index], write, gate, reverse, optimum, minimax)
        response, output = (np.stack(z, 1) for z in zip(*modes, strict=True))
        direction = basis[:, :, 0, None]+basis[:, :, 1, None]*response[:, None]
        np.testing.assert_allclose((keys[:, 63, None] @ direction), 0., rtol=0., atol=1.e-9)
        reads = prediction[:, None]+response[..., None]*residual[:, None]
        current = np.sum((reads*output[..., None]-values[-1])**2, -1)+variance*output**2
        shift = old @ direction
        change = shift*(2.*inner[..., None]+shift*g[:, None, None])
        past = (np.sum(error**2, -1)[..., None]+change).transpose(0, 2, 1) @ weights
        parts.append(np.stack((current+past+variance, output, response), -1))
    return np.stack(parts, 1)


def protected_prefix(keys):
    """Return the full linear map and the last rank-eight direction before updating."""
    mapping, = full_history(keys[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
    gram = np.zeros((len(keys), 16, 16))
    for t in range(63):
        row = keys[:, t, :, None]
        gram = truncate(gram+6.*row @ row.swapaxes(1, 2), 8)
    for t in range(64, 192):
        k = keys[:, t]
        cost = .75*gram/(378+t-64)+np.eye(16)/64.
        direction = solve(k, keys[:, 63], cost)
        if t == 191:
            break
        z = direction[..., None]
        mapping = np.concatenate([.995*(mapping-z*(k[:, None] @ mapping)), z], -1)
        gram = truncate(gram+k[..., None]*k[:, None], 8)
    return mapping, direction


def evaluate(keys, estimates, **options):
    mapping, direction = protected_prefix(keys)
    return np.stack([resolve(keys, mapping, direction, estimates, r, **options) for r in (-.6, .6)], 1)


def trial(seeds):
    factors = []
    for seed in seeds:
        noise = np.random.default_rng([seed, 251]).standard_normal((32, 16))
        diff = noise[:16]-noise[16:]
        factors.append([np.linalg.norm(diff[0])**2/32., np.linalg.norm(diff)**2/512.])
    estimates = np.asarray(factors)[:, None]*np.square(WIDTHS)[None, :, None]
    data = [evaluate(streams(seeds, 0, a), estimates) for a in (.93, .99)]
    return np.concatenate(data, axis=1), estimates


def summaries(data, estimates):
    labels = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
    sigma = ('0.10', '0.30', '0.60', '1.00', '2.00')
    names = 'STJVMENCH'
    pairs = ((0, 6), (1, 6), (3, 6), (5, 6), (6, 7), (6, 8), (0, 8), (1, 8))
    primary, desc = {}, {}
    for j, case in enumerate(labels):
        panel = data[:, j]
        for i, level in enumerate(sigma):
            tag = case+' sigma='+level
            for m, name in enumerate(names):
                for f, field in enumerate(('loss', 'gate', 'response')):
                    desc[tag+' '+name, field] = panel[:, i, m, f]
            error = panel[:, i, :, 0]
            for left, right in pairs:
                primary[tag+' '+names[left]+'_minus_'+names[right]] = error[:, left]-error[:, right]
            primary[tag+' over80'] = error[:, 2]-error[:, 8]+.2*(error[:, 6]-error[:, 2])
        for k in (3, 4, 5):
            regret = panel[:, :, k, 0]-panel[:, :, 2, 0]
            desc[case+' '+names[k], 'worst'] = np.maximum(regret[:, 1], regret[:, 3])
        for name in 'VM':
            primary[case+' worst_'+name+'_minus_E'] = desc[case+' '+name, 'worst']-desc[case+' E', 'worst']
    for i, level in enumerate(sigma):
        scope = 'sigma='+level
        single, wide = estimates[:, i].T
        desc[scope, 'row'] = single
        desc[scope, 'matrix'] = wide
        desc[scope, 'below'] = single < .09
        desc[scope, 'above'] = single > 1.
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*blocks, strict=True)))
    verify(folder/'noise_regret.csv', 251, SEEDS, *result, tolerance=1.e-8)
