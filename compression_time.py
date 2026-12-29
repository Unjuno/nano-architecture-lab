"""Experiment 248. Switch full and eight-column write directions at two boundaries."""
from itertools import permutations, product
import sys

import numpy as np

from dated_rank import compress
from dated_sketch import amplify
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from guarded_write import optimal
from key_history import KeyHistory
from prefix_history import repeated
from query_moments import Archive, StateMoments
from seed_report import report
from terminal_cost import TerminalCost, weighted_history
from trace_read import dot

TEST = range(1264800, 1268896)
MODES = tuple(''.join(m) for m in product('AB', 'AB', 'ABX'))
FIELDS = ('new', 'prefix', 'later', 'matched', 'uniform', 'length2')
SOURCES = ('local', 'tilt', 'cross')
PHASES = ('first', 'middle', 'last')
PAIRS = (('BBB', 'AAA'), ('AAB', 'AAA'), ('BBA', 'AAA'),
         ('BBB', 'BBA'), ('BBB', 'AAB'), ('BBB', 'AAX'), ('BBX', 'AAX'))


def attribution(loss):
    """Average the change A to B over all six orders of switching the three blocks."""
    delta = np.zeros((*loss['AAA'].shape, 3))
    for order in permutations(range(3)):
        mode = list('AAA')
        for i in order:
            prior = loss[''.join(mode)]
            mode[i] = 'B'
            delta[..., i] += (loss[''.join(mode)]-prior)/6.
    if np.max(abs(delta.sum(-1)-loss['BBB']+loss['AAA'])) > 1.e-10:
        raise ArithmeticError('attribution mismatch')
    return delta


def terminal(state, prefix, later, key, anchor, corr, regularized, full, small):
    query = weighted_history(prefix, later)
    cost = TerminalCost.from_history(state, query, key, anchor, alpha=ALPHA, corr=corr)
    best = cost.direction()
    exact, short, _ = np.broadcast_arrays(full, small, best)
    directions = (exact, short, best)
    scores = []
    for z in directions:
        if np.max(abs(dot(z, anchor))) > 1.e-9:
            raise ArithmeticError('marked key affected')
        args = dict(alpha=ALPHA, corr=corr)
        end = state.advance(key, z, **args)
        new = end.score(key)
        old = prefix.advance(key, z, **args).score(end.gram)
        fresh = later.advance(key, z, **args).score(end.gram)
        scores.append(np.stack([new, old, fresh, new+(378.*old+127.*fresh)/505.,
                                new+(63.*old+127.*fresh)/190., dot(z, z)], -1))
    panel = np.stack(scores, -2)
    parts = np.stack(cost.decompose(exact, short, regularized), -1)
    loss = panel[..., 3]
    if (np.min(parts[..., 0]) < -1.e-10 or
            np.max(abs(parts.sum(-1)-loss[..., 1]+loss[..., 0])) > 1.e-9):
        raise ArithmeticError('unexplained last-write change')
    for j in range(2):
        gap = loss[..., j]-loss[..., 2]
        if (gap.min() < -1.e-9 or np.max(abs(gap-cost.excess(directions[j], best))) > 1.e-9
                or np.max(abs(gap-cost.error(directions[j])+cost.error(best))) > 1.e-9):
            raise ArithmeticError('conditional minimum mismatch')
    return panel.reshape(*loss.shape[:2], len(MODES), len(FIELDS)), parts


def evaluate(keys):
    n, _, d = keys.shape
    state = StateMoments.empty(n, 1, 1, d)
    first = Archive.empty(n, 1, 1, d)
    past = Archive.empty(n, 1, 1, d)
    full = repeated(KeyHistory.collect(keys[:, :63]), 6)
    short = amplify(compress(keys[:, :63], 8), 6)
    m = keys[:, 63]
    r = np.array(CORRS)[None, :, None, None]
    for i, k in enumerate(keys.transpose(1, 0, 2)):
        x = k[:, None, None]
        if i <= 63:
            z = (.5 if i < 63 else 1.)*x
            state = state.advance(x, z, alpha=ALPHA, corr=.6)
            first = first.advance(x, z, alpha=ALPHA, corr=.6)
            if i < 63:
                first = first.append(x, state.recent)
            continue
        matrix = full.cost()
        a = optimal(k, m, matrix)
        b = short.direction(k, m)
        if i == 191:
            if (first.count, past.count, full.count, short.count) != (63, 127, 505, 505):
                raise ArithmeticError('wrong weighted history size')
            return terminal(state, first, past, x, m[:, None, None], r, matrix[:, None, None],
                            a[:, None, None], b[:, None, None])
        # Four trajectories AA, AB, BA, BB. Both histories advance for every switch.
        directions = (a, a, b, b) if i < 128 else (a, b, a, b)
        z = np.stack(directions, 1)[:, None]
        if np.max(abs(dot(z, m[:, None, None]))) > 1.e-10:
            raise ArithmeticError('unprotected intermediate write')
        state = state.advance(x, z, alpha=ALPHA, corr=r)
        first = first.advance(x, z, alpha=ALPHA, corr=r)
        past = past.advance(x, z, alpha=ALPHA, corr=r).append(x, state.recent)
        full, short = full.append(k), short.append(k)
    raise ValueError('missing terminal write')


def trial(seeds):
    panels = [evaluate(series(seeds, 0, 16, a)) for a in ANGLES]
    return tuple(np.concatenate(parts, 1) for parts in zip(*panels, strict=True))


def metrics(scores, terms):
    if scores.shape[1:] != (4, 12, 6) or terms.shape != (len(scores), 4, 4, 3):
        raise ValueError('incomplete timing panel')
    primary, desc = {}, {}
    for i, (a, r) in enumerate(product(ANGLES, CORRS)):
        tag = f'a={a:.2f} r={r:+.1f}'
        for j, mode in enumerate(MODES):
            for field, values in zip(FIELDS, scores[:, i, j].T, strict=True):
                desc[tag+' '+mode, field] = values
        for j, name in enumerate(('AA', 'AB', 'BA', 'BB')):
            for field, values in zip(SOURCES, terms[:, i, j].T, strict=True):
                desc[tag+' '+name, field] = values
        for summary in ('matched', 'uniform'):
            loss = {m: desc[tag+' '+m, summary] for m in MODES}
            label = tag+' '+summary+' '
            for m, n in (PAIRS if summary == 'matched' else PAIRS[:5]):
                primary[label+m+'_minus_'+n] = loss[m]-loss[n]
            first, middle, last = attribution(loss).T
            for k, x in zip(PHASES, (first, middle, last), strict=True):
                primary[label+k] = x
            primary[label+'last_minus_rest'] = last-(first+middle)
            primary[label+'middle_minus_first'] = middle-first
        for name in ('AA', 'BB'):
            for field in SOURCES:
                primary[tag+' '+name+' '+field] = desc[tag+' '+name, field]
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        results = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *results, rng_seed=248, count_repeats=True)
