"""Evaluate just the falling pulse used by the conditional width experiments."""
from functools import partial

from readout_strength import sample


def draw(seeds, scales, levels, training, codebook, evaluator):
    return sample(seeds, scales, levels, training, partial(evaluator, codebook=codebook),
                  with_corr=True, falling_pulse_only=True)


def dataset(pool, scales, levels, training, codebook, seeds, evaluator):
    chunks = [seeds[i:i+6] for i in range(0, len(seeds), 6)]
    records = pool.starmap(draw, [(s, scales, levels, training, codebook, evaluator) for s in chunks])
    return [(len(s), r) for s, r in zip(chunks, records, strict=True)]
