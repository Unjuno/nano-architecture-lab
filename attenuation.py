"""Separate forced-write attenuation from subtracting the anchor output."""
import argparse
import csv
import sys

import numpy as np

from forced_tail import tail_mask
from lab import step
from order_bias import choose, reorder, sample


def attenuate(keys, forced, strength):
    """Normalize after removing a fraction of each forced key's anchor component."""
    if strength == 0:
        return keys
    out = keys.copy()
    anchor = keys[:, :1]
    projection = (keys * anchor).sum(-1, keepdims=True) * anchor
    changed = (keys - strength * projection)[forced]
    norm = np.linalg.norm(changed, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError('degenerate forced key')
    out[forced] = changed / norm
    return out


def encode_selected(selected):
    """Independent unit values represented in the basis of accepted positions."""
    batch, budget, dim = selected.shape
    state = np.zeros((batch, dim, budget))
    for i, key in enumerate(selected.transpose(1, 0, 2)):
        value = np.zeros((batch, budget))
        value[:, i] = 1
        state, _ = step(state, key, value, key)
    return state


def errors(keys, active, forced, state, subtract, sigma=.03):
    # q^T S - (q^T a) a^T S uses the same noisy state for both outputs.
    queries = keys
    if subtract != 'none':
        if subtract not in ('tail', 'later'):
            raise ValueError('unknown output correction')
        scope = forced if subtract == 'tail' else np.arange(keys.shape[1])[None] > 0
        anchor = keys[:, :1]
        queries = keys - scope[..., None] * (keys * anchor).sum(-1, keepdims=True) * anchor
    response = queries @ state
    rows, positions = np.nonzero(active)
    response[rows, positions, np.tile(np.arange(state.shape[-1]), len(keys))] -= 1.
    return ((response**2).sum(-1) + (~active)
            + sigma**2 * (queries**2).sum(-1))


def evaluate(keys, writes):
    batch, count, dim = keys.shape
    active = np.column_stack((np.ones(batch, dtype=bool), writes))
    forced = np.column_stack((np.zeros(batch, dtype=bool), tail_mask(writes)))
    selected = keys[active].reshape(batch, -1, dim)
    budget = selected.shape[1]
    mask = forced[active].reshape(batch, budget)
    for strength in (0., .25, .5, .75, 1.):
        state = encode_selected(attenuate(selected, mask, strength))
        for subtract in ('none', 'tail', 'later'):
            e = errors(keys, active, forced, state, subtract)
            later = e[:, 1:] * writes
            yield (strength, subtract), np.column_stack((
                e[:, 0], later.sum(1) / (budget - 1), e[:, 1:].mean(1),
                e.mean(1), np.where(active, e, 1.).mean(1),
                (e * forced).sum(1) / (budget - 1)))


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    metrics = ['first', 'accepted_later', 'all_later', 'mean', 'masked', 'tail_share']
    writer.writerow(['count', 'budget', 'order', 'sorted', 'gate', 'strength', 'subtract',
                     *metrics, *[m + suffix for m in metrics for suffix in ('_delta', '_se')]])
    for count, budget in ((32, 16), (64, 8)):
        keys, scores, priorities = sample(count, seeds)
        rows = np.arange(len(keys))[:, None]
        for direction, fraction in (('iid', 0.), ('high_first', .75),
                                    ('high_last', .75), ('high_last', 1.)):
            size = round((count - 1) * fraction)
            order = reorder(scores, priorities, size, direction == 'high_first')
            ordered = np.concatenate([keys[:, :1], keys[rows, order + 1]], axis=1)
            for weight, name in enumerate(('dynamic', 'fixed')):
                writes = choose(scores[rows, order], budget, weight)
                for setting, values in evaluate(ordered, writes):
                    if setting == (0., 'none'):
                        baseline = values
                    change = values - baseline
                    paired = np.column_stack((change.mean(0), change.std(0, ddof=1)
                                              / np.sqrt(len(keys))))
                    stats = [*values.mean(0), *paired.ravel()]
                    writer.writerow([count, budget, direction, size, name, *setting,
                                     *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(14400, 16448) if args.holdout else range(13350, 14374))
