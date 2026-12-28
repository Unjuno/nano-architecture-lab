"""Bootstrap joint mean intervals with paired, equally weighted seed rows."""
import numpy as np


def _counted_means(centered, indices):
    """Reuse repeated seed rows without creating a draws × seeds × metrics array."""
    n = len(centered)
    offset = np.arange(len(indices))[:, None]*n
    counts = np.bincount((indices+offset).ravel(), minlength=indices.size).reshape(indices.shape)
    return (counts @ centered)/n


def simultaneous(values, rng_seed, *, draws=20000, chunk=100, count_repeats=False):
    """Return mean, standard error, lower, upper and the common max-|t| multiplier.

    Each resample uses the same indices for every column. Scale deviations by
    the standard errors of the original sample, including zero for constants.
    Counting repeated indices reduces memory for wide panels. It changes the
    floating-point summation order, so earlier experiments retain direct indexing.
    """
    x = np.asarray(values, dtype=float)
    if (x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all()
            or draws < 1 or chunk < 1):
        raise ValueError('need finite seed rows, at least two seeds and positive draw sizes')
    mean = x.mean(0)
    se = x.std(0, ddof=1)/np.sqrt(len(x))
    constant = np.ptp(x, axis=0) == 0
    mean[constant] = x[0, constant]
    se[constant] = 0.
    rng = np.random.default_rng(rng_seed)
    maxima = np.empty(draws)
    centered = np.divide(x-mean, se, out=np.zeros_like(x), where=se > 0)
    for start in range(0, draws, chunk):
        block = maxima[start:start+chunk]
        indices = rng.integers(len(x), size=(len(block), len(x)))
        if count_repeats:
            sampled = _counted_means(centered, indices)
        else:
            sampled = centered[indices].mean(1)
        block[:] = np.abs(sampled).max(1)
    multiplier = np.quantile(maxima, .95)
    return mean, se, mean-multiplier*se, mean+multiplier*se, multiplier
