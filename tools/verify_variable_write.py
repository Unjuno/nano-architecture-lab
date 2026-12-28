"""Check 224 with triangular solves for the value and four scalar sequences."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular

if __package__:
    from .verify_innovation import correlation_column
    from .verify_marked_gate import directions
    from .verify_panels import verify
else:
    from verify_innovation import correlation_column
    from verify_marked_gate import directions
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1069200, 1077392)
REGIMES = ('binary', 'five', 'alternate', 'weak', 'full')
LABELS = 'F H T O P C A L X D J'.split()
TIMES = (64, 65, 66, 67, 68, 69, 70, 71, 95, 191)
RATES = (.5, .75, .9, .99, 1.)


def sequences(seeds):
    time = np.arange(192)
    pulse = (time > 63) & (time < 124)
    pair = np.stack([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])

    def raw(i, shape):
        return np.stack([np.random.default_rng([s, 197, i]).normal(size=shape) for s in seeds])

    def draw(index, corr, first):
        series = np.broadcast_to(corr[:, None, None], (192, len(seeds), 1)).copy()
        series[64, :, 0] = first
        return directions(raw(index, (192, 16)), series)

    keys = draw(0, np.where(pulse, .93, .98), pair[:, 0])
    v = np.stack([draw(i, np.where(pulse, -.6, .6), pair[:, 1]*1.6-.8) for i in (1, 2)])
    noise = np.empty((2, len(seeds), 10, 16, 16))
    for i in range(2):
        noise[i][:, [0, 7, 8, 9]] = raw(i+3, (4, 16, 16))
        noise[i, :, 1:7] = raw(i+5, (6, 16, 16))
    return keys, v, noise*(.03/4.), pair[:, 0]


def rates(seeds, code, stream):
    beta = np.full((len(seeds), 192), .5)
    beta[:, 63] = 1.
    if code < 3:
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng((seed, 224, code+stream))
            if code == 2:
                beta[i, 64:] = np.resize([.5, 1.] if rng.integers(2) == 0 else [1., .5], 128)
            else:
                beta[i, 64:] = rng.choice(RATES if code else [.5, 1.], 128)
    elif code == 4:
        beta[:, 64:] = 1.
    return beta


def solve(b, beta, data):
    """Triangular residuals for one or more scalar streams, all written at beta."""
    system = np.eye(192)+beta[:, :, None]*b
    rhs = beta[:, :, None, None]*data.transpose(1, 2, 0, 3)
    blocks = [solve_triangular(lhs, v.reshape(192, -1), lower=True, unit_diagonal=True)
              for lhs, v in zip(system, rhs, strict=True)]
    return np.stack(blocks).reshape(rhs.shape).transpose(2, 0, 1, 3)


def trial(seeds):
    k, v, noise, alignment = sequences(seeds)
    time = np.arange(192)
    decay = np.tril(.995**(time[:, None]-time))
    basis = (k @ k.swapaxes(1, 2))*np.tril(decay, -1)
    y_target = v[:, :, 63, None, :]
    results = []
    for i in range(5):
        beta, control = (rates(seeds, i, stream) for stream in (0, 3))
        residual = solve(basis, beta, v)
        x = basis @ residual
        size = np.linalg.norm(x, axis=-1)
        r = (x*v).sum(-1)/np.where(size == 0., 1., size)
        use = (alignment >= .665) | ((alignment >= .2) & (r[:, :, 64] < 0.))
        column = correlation_column(r.clip(-1., 1.), 63)[..., 0]
        corr = np.where(use[..., None], column, time == 63)
        inputs = np.stack([np.broadcast_to(time == 63, corr.shape), corr*(time <= 63), corr], -1)
        paths = solve(basis, beta, inputs)
        # Feedback deletes a high-rate injection and acts like a full overwrite
        # on the trace, while both the main state and the proxies stay unchanged.
        replace = (beta >= .75) & (time > 63)
        feedback = solve(basis, np.where(replace, 1., beta), (corr*~replace)[..., None])
        readings, extra = [], []
        for j, t in enumerate(TIMES):
            weights = k.swapaxes(1, 2)*decay[t]
            state = weights @ residual+noise[:, :, j]
            directions_at_t = (weights @ paths).swapaxes(-1, -2)
            f, h, q = [directions_at_t[..., m, :] for m in range(3)]
            d = (weights @ feedback)[..., 0]
            key = k[:, t]
            b_t = beta[:, t, None]
            u = corr[:, :, t, None]*key
            omitted = q-b_t*u
            earlier = ((k.swapaxes(1, 2)*decay[t-1]) @ paths)[..., 2]
            along = (earlier*key).sum(-1, keepdims=True)*key
            projected = .995*(earlier-along)

            def loss(y, *queries):
                ordinary = np.linalg.norm(k[:, 63, None, :] @ y, axis=-1)
                z = np.stack(queries, 2) @ y
                norm = np.linalg.norm(z, axis=-1)
                if (norm == 0).any():
                    raise ArithmeticError('zero reference direction')
                return np.sum((z/norm[..., None]*ordinary[..., None]-y_target)**2, -1).mean(0)

            first, prior, full, o, p, destructive = loss(state, f, h, q, omitted, projected, d).T
            current = np.where(beta[:, t] > .5, p, full)
            only = current if j == 0 else full
            prev = current if j == 0 else np.where(beta[:, t-1] > .5, p, full)
            swap = current if j == 0 else np.where(control[:, t] > .5, p, full)
            old = np.where(beta[:, t] == 1., first, full) if not j else full
            readings.append(np.stack([first, prior, full, o, p, current, only, prev, swap,
                                      destructive, old], 1))
            if i == 1:
                # Replace just the last residual of both state and query.
                written = key[..., None]*(v[:, :, t]-x[:, :, t])[:, :, None, :]
                counter = []
                for rate in RATES:
                    y = state+(rate-b_t)[..., None]*written
                    left_out = omitted+.995*(b_t-rate)*along
                    counter.append(loss(y, left_out+rate*u, left_out, projected))
                extra.append(np.stack(counter, 1))
        if i == 1:
            interventions = np.stack(extra, 1)
        results.append(np.stack(readings, 1))
    return np.stack(results, 1), interventions


def summaries(measured, extra):
    primary, desc = {}, {}
    groups = [('middle', np.arange(1, 7)), ('late', np.arange(7, 10)),
              ('dense', np.arange(8)), ('sparse', [0, 7, 8, 9])]
    for i, regime in enumerate(REGIMES):
        for tag, inds in groups:
            prefix = regime+' '+tag
            y = measured[:, i][:, inds]
            pairs = []
            if i < 3:
                others = (2, 4, 6, 7, 8, 9, 10, 1) if tag in ('dense', 'sparse') else (2, 4, 9, 7)
                pairs = [(idx, 5) for idx in others]
            elif tag in ('dense', 'sparse'):
                pairs = [(4, 2)] if i == 3 else [(4, 2), (9, 5)]
            for a, b in pairs:
                key = f'{prefix} {LABELS[a]}_minus_{LABELS[b]}'
                primary[key] = (y[:, :, a]-y[:, :, b]).mean(1)
            for j, method in enumerate(LABELS):
                desc[prefix, method] = y[:, :, j].mean(1)
        for index, t in enumerate(TIMES):
            for j, method in enumerate(LABELS):
                desc[f'{regime} lag={t-63}', method] = measured[:, i, index, j]
    for tag, indices in [('first', [0]), *groups[:2]]:
        for j, rate in enumerate(RATES):
            key = f'intervene {tag} b={rate:.2f}'
            obs = extra[:, indices, j, :]
            for i, method in enumerate('TOP'):
                desc[key, method] = obs[:, :, i].mean(1)
                if i == 0 or (i == 1 and rate < 1.):
                    primary[key+' '+method+'_minus_P'] = (obs[:, :, i]-obs[:, :, 2]).mean(1)
    return primary, desc


def collect():
    parts = []
    for start in range(0, len(SEEDS), 32):
        parts.append(trial(SEEDS[start:start+32]))
        if len(parts) % 16 == 0:
            print(start+32, 'reference seeds', flush=True)
    return tuple(np.concatenate(blocks) for blocks in zip(*parts, strict=True))


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    verify(directory/'variable_write.csv', 224, SEEDS, *summaries(*collect()), tolerance=1e-10)
