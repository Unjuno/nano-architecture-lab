"""Experiment 227. Hold the marked state fixed and vary the first write rate."""
import sys

import numpy as np

from correlated_power import chain
from lab import unit, write_with_prediction
from moving_row import dot, peak_rate, rotation
from seed_report import report

TEST = range(1094300, 1102492)
WIDTHS = (17, 24, 64)
ALPHA = .995
PATHS = {'pulse': (.93, -.6), 'boundary': (.93, -ALPHA/(2.*.93)), 'mild': (.93, -.3),
         'oblique': (.50, -.6), 'positive': (.93, .1)}
FIELDS = ('half', 'three_quarters', 'full', 'peak', 'full_worse', 'probability', 'overlap',
          'outside2', 'peak_rate')


def generate(seeds, stream, width, corr):
    suffix = [] if width == 16 else [width]
    raw = np.array([np.random.default_rng([s, 197, stream, *suffix]).normal(size=(65, width))
                    for s in seeds])
    history = chain(raw[:, :64], np.full((len(seeds), 63), corr))
    prev = history[:, -1]
    innovation = unit(raw[:, 64]-dot(prev, raw[:, 64])[:, None]*prev)
    return history, innovation


def panel(keys, tangent, values, xi):
    n, _, d = keys.shape
    dim = values.shape[-1]
    state = np.zeros((n, d, dim))
    for i in range(64):
        state = write_with_prediction(state, keys[:, i], values[:, i],
                                      alpha=ALPHA, beta=1. if i == 63 else .5)[0]
    target = values[:, -1]
    result, turns = [], {}
    for a, r in PATHS.values():
        if a not in turns:
            key = a*keys[:, -1]+np.sqrt(1.-a*a)*tangent
            turns[a] = rotation(state, key)
        turn = turns[a]
        new = r*target+np.sqrt(1.-r*r)*xi
        overlap = turn.scale*a
        if not (abs(dot(turn.axis, target)-overlap) < 1.e-11).all():
            raise ArithmeticError('marked axis identity')
        peak = peak_rate(a, r, alpha=ALPHA)

        def risk(b, v=new):
            return turn.loss(target, v, alpha=ALPHA, beta=b)

        half, three, full, worst = [risk(b) for b in (.5, .75, 1., peak)]
        incoming = dot(turn.axis, new)
        outside = turn.outside(new)
        if not (dot(outside, outside) > 0.).all():
            raise ArithmeticError('degenerate innovation')
        if not np.array_equal(full > half, incoming > -.5*ALPHA*turn.scale):
            raise ArithmeticError('gate ordering')
        if r < 0.:
            unit_tangent = unit(turn.axis-overlap[:, None]*target)
            reflected = new-2.*dot(new, unit_tangent)[:, None]*unit_tangent
            mirror = ALPHA/(ALPHA-2.*r*a)
            if not (abs(risk(mirror, reflected)-full) < 1.e-10).all():
                raise ArithmeticError('reflected gate identity')
        probability = turn.full_worse_probability(a, r, alpha=ALPHA)
        result.append(np.column_stack([half, three, full, worst, full > half, probability,
                                       overlap, dot(outside, outside), np.full(n, peak)]))
    return np.stack(result, 1)


def trial(seeds):
    keys, tangent = generate(seeds, 0, 16, .98)
    panels = []
    for p in WIDTHS:
        rows = [panel(keys, tangent, *generate(seeds, i, p, .6)) for i in (1, 2)]
        panels.append(np.mean(rows, axis=0))
    return np.stack(panels, 1)


def metrics(data):
    if data.shape[1:] != (len(WIDTHS), len(PATHS), len(FIELDS)):
        raise ValueError('wrong dimensions')
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, name in enumerate(PATHS):
            label = f'p={p} {name}'
            values = dict(zip(FIELDS, data[:, i, j].T, strict=True))
            for field, v in values.items():
                desc[label, field] = v
            primary[label+' full_minus_half'] = values['full']-values['half']
            primary[label+' chance'] = values['full_worse']-.5
            primary[label+' calibration'] = values['full_worse']-values['probability']
            if name != 'positive':
                for field in ('half', 'full'):
                    primary[label+' peak_minus_'+field] = values['peak']-values[field]
            primary[label+' peak_minus_three'] = values['peak']-values['three_quarters']
    return primary, desc


if __name__ == '__main__':
    chunks = []
    for i in range(0, len(TEST), 128):
        chunks.append(trial(TEST[i:i+128]))
        if len(chunks) % 4 == 0:
            print(i+128, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(chunks)),
               rng_seed=227, count_repeats=True)
