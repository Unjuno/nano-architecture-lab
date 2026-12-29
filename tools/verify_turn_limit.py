"""Experiment 233 via direct queries, constrained systems and a two-by-two determinant."""
from decimal import Decimal, localcontext
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_guarded_sequence import query_paths, streams
    from .verify_guarded_tradeoff import solve
    from .verify_marked_gate import full_history
    from .verify_panels import verify
else:
    from verify_guarded_sequence import query_paths, streams
    from verify_guarded_tradeoff import solve
    from verify_marked_gate import full_history
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1140300, 1144396)


def scalar_path(count):
    """Eliminate the rotating basis to reproduce the three-dimensional example."""
    with localcontext() as ctx:
        ctx.prec = 64
        alpha = Decimal('.995')
        co = Decimal(3).sqrt()/2
        height = alpha
        result = []
        for j in range(count):
            mass = height**2/(height**2+alpha**(2*j))
            lam = 1/Decimal(12)+Decimal('.75')*mass
            # Solve the active two-coordinate system by Cramer's rule.
            a, b, c = lam+co**2, co/2, 1/Decimal(3)
            x = (c*co-b/2)/(a*c-b*b)
            y = (a/2-b*co)/(a*c-b*b)
            err = 1+alpha*co*height
            height = ((alpha*height-err*x)**2+(err*y)**2).sqrt()
            result.append(float(height))
    return np.array(result)


def select(z, k, m):
    """Compute the admissible squared norm from det(B² I - A^T A) >= 0."""
    p = k-(m*k).sum(1, keepdims=True)*m
    t2 = np.sum(p*p, axis=1, keepdims=True)
    c = (z*k[:, None]).sum(-1)
    direct = (c/t2)[..., None]*p[:, None]
    perpendicular = z[:, 1]-direct[:, 1]
    tau = (.9975/.995)**2
    det = (1.-c[:, 1])**2
    # For the two active squared singular values, their product is det and
    # their sum is 1 + det + ||p||² ||z_perp||². The larger must be <= tau.
    room = tau+det/tau-1.-det
    extra = (perpendicular**2).sum(1)*t2[:, 0]
    clipped = np.minimum(1., np.sqrt(room/np.maximum(extra, 1.e-30)))
    chosen = direct[:, 1]+perpendicular*clipped[:, None]
    trace = 1.+det+np.sum((chosen-direct[:, 1])**2, 1)*t2[:, 0]
    root = (trace+np.sqrt(np.maximum(0., trace**2-4.*det)))*.5
    if not (root <= tau+1.e-10).all() or not (abs(root[clipped < 1.]-tau) < 1.e-10).all():
        raise ArithmeticError('operator cap or saturation failed')
    return np.stack([z[:, 0], chosen, direct[:, 2]], 1)


def run(keys, init, reference, values):
    n = len(keys)
    m = keys[:, 63]
    total = np.repeat((init @ values[:, :64])[:, None], 5, axis=1)
    records = []
    for t in range(64, 192):
        decay = .995**(t-63)
        k, v = keys[:, t], values[:, t]
        before = total[:, :3].reshape(-1, 16, 32)
        gram = before @ before.transpose(0, 2, 1)
        cost = .75*gram/np.trace(gram, axis1=1, axis2=2)[:, None, None]+np.eye(16)/64.
        base = solve(k.repeat(3, axis=0), m.repeat(3, axis=0), cost).reshape(n, 3, 16)
        z = np.concatenate([select(base, k, m), reference[:, t-64]], 1)
        delta = v[:, None]/decay-(k[:, None, None] @ total)[:, :, 0]
        total = total+z[..., None]*delta[:, :, None]
        if t not in (64, 71, 95, 191):
            continue
        actual = decay*total
        error = np.sum((keys[:, None, :t+1] @ actual-values[:, None, :t+1])**2, axis=-1)
        mark = np.sum(((m[:, None, None] @ total)[:, :, 0]-values[:, 63:64])**2, 2)
        past = np.concatenate([error[:, :, :63], error[:, :, 64:t]], 2)
        incoming = error[:, :, t]
        old = past.mean(-1)
        records.append(np.stack([incoming, old, incoming+old, error[:, :, :63].mean(-1),
                                 np.sum(actual**2, (2, 3)), np.sum((decay*delta)**2, 2), mark], 2))
    return np.stack(records, 1)


def trial(seeds):
    result = []
    for a in (.93, .99):
        k = streams(seeds, 0, a)
        init, = full_history(k[:, :64], np.r_[np.full(63, .5), 1.], np.full(64, .995), [63])
        baseline = query_paths(k)[:, :, [3, 5]]
        for r in (-.6, .6):
            result.append(np.mean([run(k, init, baseline, streams(seeds, j, r)) for j in (1, 2)], 0))
    return np.stack(result, 1)


def summaries(data):
    primary, desc = {}, {}
    names = ('M', 'L', 'R', 'I', 'T')
    fields = 'new old joint prefix size pre mark'.split()
    for j, label in enumerate(('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')):
        for t, lag in enumerate([1, 8, 32, 128]):
            tag = f'{label} lag={lag}'
            x = data[:, j, t]
            for a, mode in enumerate(names):
                for b, field in enumerate(fields):
                    desc[tag+' '+mode, field] = x[:, a, b]
            for field in {0: [2], 3: [2, 0, 1, 4, 5]}.get(t, []):
                for lhs in [0, 2, 3, 4]:
                    key = f'{tag} {fields[field]} {names[lhs]}_minus_L'
                    primary[key] = x[:, lhs, field]-x[:, 1, field]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(SEEDS), 32):
        batches.append(trial(SEEDS[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'reference seeds', flush=True)
    verify(folder/'turn_limit.csv', 233, SEEDS, *summaries(np.concatenate(batches)), tolerance=1.e-8)
