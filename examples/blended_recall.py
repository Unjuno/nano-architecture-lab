"""Compare experiment 230's fixed table with hard switching on the same writes."""
from pathlib import Path

import numpy as np

from blend_energy import LAGS, MARK, TEST, SIGMAS
from blended_read import BlendedMemory, load
from projected_energy import ProjectedEnergyMemory
from term_retention import inputs
from variable_write import schedule

ROOT = Path(__file__).resolve().parents[1]


def run(seeds, table):
    """Per seed, noise level and lag, return B, G, H losses and both mixing weights."""
    keys, values, noise = inputs(seeds)
    rates = schedule(seeds, 'five')
    n, steps, d = keys.shape
    p = values.shape[-1]
    shape = (2*n, d, p)
    truth = values[:, :, MARK].reshape(2*n, p)
    data = []
    for sigma in SIGMAS:
        base = ProjectedEnergyMemory(*shape)
        shared, timed = [BlendedMemory(*shape, table=table, sigma=sigma, timed=t) for t in (False, True)]
        rows = []
        for i in range(steps):
            lag = i-MARK
            query = lag in LAGS
            jitter = sigma*noise[:, :, len(rows)].reshape(shape) if query else None
            key = np.tile(keys[:, i], (2, 1))
            value = values[:, :, i].reshape(2*n, p)
            beta = np.tile(rates[:, lag-1], 2) if lag > 0 else 1. if not lag else .5
            results = [model.step(key, value, alpha=.995, beta=beta, mark=not lag,
                                  query=query, noise=jitter) for model in (base, shared, timed)]
            if query:
                if not (np.array_equal(base.state, shared.state) and np.array_equal(base.state, timed.state)):
                    raise ArithmeticError('readout changed the recurrent state')
                losses = [np.sum((result.output-truth)**2, axis=1) for result in results]
                weights = [result.weight for result in results[1:]]
                rows.append(np.column_stack([*losses, *weights]).reshape(2, n, 5).mean(0))
        data.append(np.stack(rows, 1))
    return np.stack(data, 1)


if __name__ == '__main__':
    sample = run(TEST[:128], load(ROOT/'blend_reference.csv'))
    print('sigma       B          G          H        B - H')
    for level, (b, g, h) in zip(SIGMAS, sample[..., :3].mean((0, 2)), strict=True):
        print(f'{level:5.2f}   {b:.6f}   {g:.6f}   {h:.6f}   {b-h:+.6f}')
