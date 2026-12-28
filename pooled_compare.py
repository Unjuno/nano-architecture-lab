"""Experiment 219. Recalibrate on independent live sequences at the same read time."""
import sys

import numpy as np

from energy_read import unit_and_norm
from length_exchange import load_reference
from marked_gate import LAGS, MARK, sample, schedules
from pooled_read import amplitude, pooled_size, selected_unit
from predicted_memory import CompactMemory
from projection_limit import SIGMAS
from route_trace import sample as varied_transition
from seed_report import report
from tilt_read import basis
from timed_read import rotate_at
from trace_gates import gate_schedule
from trace_read import dot

TEST = range(969300, 1002068)
BLOCK = 32
GROUPS = TEST[::BLOCK]
LAWS = ('pulse', 'edge', 'smooth')
WRITES = (.5, 1.)
CELLS = [f'{law} beta={b:.1f} sigma={s:.2f}' for law in LAWS for b in WRITES for s in SIGMAS]
METHODS = ('E', 'S', 'Q', 'B4', 'B16', 'L15', 'X16', 'A16')
FIELDS = (*METHODS, 'signal', 'squared_size', 's_length', 'q_length', 'pooled_length',
          'component', 'length_gap_squared', 'cross_term', 'absent', 'identity_error')
CONTRASTS = (('E', 'Q'), ('S', 'Q'), ('S', 'B16'), ('Q', 'B16'), ('B4', 'B16'),
             ('L15', 'B16'), ('X16', 'B16'), ('A16', 'B16'))


def inputs(seeds, law):
    if law == 'edge':
        return varied_transition(seeds)
    key, values, _, _ = schedules()
    if law == 'smooth':
        key.fill(.98)
        values.fill(.6)
    elif law != 'pulse':
        raise ValueError('unknown sequence law')
    return sample(seeds, key, values)


def controls(squared):
    """Leave self out of its own half, or use all 16 members of the opposite half."""
    x = np.asarray(squared)
    if x.shape[-1] % BLOCK:
        raise ValueError('incomplete 32-sequence block')
    halves = x.reshape(*x.shape[:-1], -1, 2, 16)
    total = halves.sum(-1, keepdims=True)
    leave = np.sqrt(np.maximum(0., total-halves)/15.)
    cross = np.sqrt(total[..., ::-1, :]/16.)
    return leave.reshape(x.shape), np.broadcast_to(cross, halves.shape).reshape(x.shape)


def score(observed, direction, target, reference, active):
    first = basis(observed, direction)
    unit, missing = selected_unit(observed, first, active)
    base = unit_and_norm(first.projected)[0]
    signal = unit_and_norm(direction)[1]
    squared = dot(first.projected, first.projected)
    denominators = [np.sqrt(reference), pooled_size(squared, 4), pooled_size(squared, 16),
                    *controls(squared)]
    q, b4, b16, leave, cross = [amplitude(signal, den, missing) for den in denominators]
    s = first.length

    def error(v, length):
        diff = length[..., None]*v-target
        return dot(diff, diff)

    scores = [error(base, s), error(unit, s), error(unit, q), error(unit, b4), error(unit, b16),
              error(unit, leave), error(unit, cross),
              error(base, amplitude(signal, denominators[2], first.absent))]
    component = dot(unit, target)
    delta = q-b16
    interaction = 2.*delta*(b16-component)
    discrepancy = np.abs(scores[2]-scores[4]-(delta**2+interaction))
    if not (discrepancy <= 1e-12).all():
        raise ArithmeticError('length substitution identity did not hold')
    panel = np.stack([*scores, signal, squared, s, q, b16, component, delta**2,
                      interaction, missing, discrepancy], -1)
    # First average redraws, then the 32 distinct sequences in one resampling unit.
    return panel.mean(0).reshape(-1, BLOCK, len(FIELDS)).mean(1)


def replay(keys, values, noise, writing, references):
    n, steps, d = keys.shape
    p = values.shape[-1]
    memory = CompactMemory(2*n, d, p)
    alpha, beta = gate_schedule(.995, writing)
    panels = []
    for t in range(steps):
        memory.write(np.tile(keys[:, t], (2, 1)), values[:, :, t].reshape(2*n, p),
                     alpha=alpha[t], beta=beta[t], mark=t == MARK)
        lag = t-MARK
        if lag in LAGS:
            j = len(panels)
            cell = []
            for i, sigma in enumerate(SIGMAS):
                y = memory.state.reshape(2, n, d, p)+sigma*noise[:, :, j]
                cell.append(score(y, memory.trace.direction.reshape(2, n, d), values[:, :, MARK],
                                  references[i, j], rotate_at(lag, writing, sigma)))
            panels.append(np.stack(cell, 1))
    return np.stack(panels, 2)


def trial(seeds, references):
    if len(seeds) == 0 or len(seeds) % BLOCK:
        raise ValueError('whole blocks of 32 seeds required')
    panels = []
    for law in LAWS:
        observations = inputs(seeds, law)
        for i, b in enumerate(WRITES):
            panels.append(replay(*observations, b, references[2*i]))
    return np.concatenate(panels, 1)


def metrics(data):
    if data.shape[1:] != (len(CELLS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete calibration panel')
    primary, desc = {}, {}
    for i, (name, panel) in enumerate(zip(CELLS, data.swapaxes(0, 1), strict=True)):
        mean = panel.mean(1)
        for left, right in CONTRASTS:
            key = f'{name} {left}_minus_{right}'
            primary[key] = mean[:, METHODS.index(left)]-mean[:, METHODS.index(right)]
        if i >= 4:
            primary[name+' shift'] = (primary[name+' Q_minus_B16']
                                      -primary[CELLS[i % 4]+' Q_minus_B16'])
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for field, column in zip(FIELDS, rows.T, strict=True):
                desc[f'{name} lag={lag}', field] = column
    return primary, desc


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: pooled_compare.py pairs.csv < length_reference.csv')
    references = load_reference(sys.stdin)
    batches = []
    for start in range(0, len(TEST), 128):
        batches.append(trial(TEST[start:start+128], references))
        if len(batches) % 16 == 0:
            print(start+128, 'sequences', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, GROUPS, *metrics(np.concatenate(batches)),
               rng_seed=219, count_repeats=True)
