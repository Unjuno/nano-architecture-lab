"""Bootstrap joint mean intervals with paired, equally weighted seed rows."""
import numpy as np


def simultaneous(values, rng_seed, *, draws=20000, chunk=100):
    """Return mean, standard error, lower, upper and the common max-|t| multiplier.

    Each resample uses the same indices for every column. Scale deviations by
    the standard errors of the original sample, including zero for constants.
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
        block[:] = np.abs(centered[indices].mean(1)).max(1)
    multiplier = np.quantile(maxima, .95)
    return mean, se, mean-multiplier*se, mean+multiplier*se, multiplier
