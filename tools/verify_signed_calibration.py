"""Check 252 using direct signed residuals, full history and optimal responses."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_dated_rank import streams
    from .verify_noise_regret import evaluate
    from .verify_panels import verify
else:
    from verify_dated_rank import streams
    from verify_noise_regret import evaluate
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1281600, 1285696)


def ratios(seed):
    # Only the independent difference and the common post-query offset remain.
    noise = np.random.default_rng([seed, 252]).normal(size=(4, 256))
    residual = noise[2]-noise[3]
    base = residual @ residual/512.
    result = [base, .25*base]
    for share in (.75, .375):
        reversed_rows = .5*residual+2.*np.sqrt(share)*noise[1]
        partial = np.r_[.5*residual[:128], reversed_rows[128:]]
        result.extend([partial @ partial/512., reversed_rows @ reversed_rows/512.])
    return result


def signed_choices(variance, estimates, write, gate, reverse, optimum, minimax):
    independent, same, half, all_rows, mixed, opposite = estimates.T
    return (optimum(variance), (write(reverse), reverse), optimum(independent),
            optimum(same), optimum(half), optimum(all_rows), optimum(mixed),
            optimum(opposite), minimax)


def trial(seeds):
    estimates = np.asarray([ratios(s) for s in seeds])[:, None]*np.array([.25, 1.])[None, :, None]
    data = [evaluate(streams(seeds, 0, a), estimates, widths=(.5, 1.), bounds=(.25, 1.),
                     select=signed_choices) for a in (.93, .99)]
    return np.concatenate(data, axis=1), estimates


def summaries(panel, estimates):
    labels = ('a=0.93 r=-0.6', 'a=0.93 r=+0.6', 'a=0.99 r=-0.6', 'a=0.99 r=+0.6')
    names = 'JTDHBAMPE'
    pairs = ((1, 2), (3, 1), (3, 4), (3, 5), (5, 4), (1, 4), (4, 2), (3, 6),
             (6, 7), (1, 7), (1, 6))
    primary, desc = {}, {}
    for k, case in enumerate(labels):
        data = panel[:, k]
        for i, level in enumerate(('0.50', '1.00')):
            tag = case+' sigma='+level
            for m, name in enumerate(names):
                for f, field in enumerate(('loss', 'gate', 'response')):
                    desc[tag+' '+name, field] = data[:, i, m, f]
            x = data[:, i, :, 0]
            for a, b in pairs:
                primary[tag+' '+names[a]+'_minus_'+names[b]] = x[:, a]-x[:, b]
            primary[tag+' over80'] = x[:, 2]-x[:, 4]+.2*(x[:, 3]-x[:, 2])
        primary[case+' low_E_minus_D'] = data[:, 0, 8, 0]-data[:, 0, 2, 0]
        primary[case+' high_H_minus_E'] = data[:, 1, 3, 0]-data[:, 1, 8, 0]
    for j, name in enumerate(names[2:8]):
        estimate = 4.*estimates[:, 0, j]
        desc[name, 'estimate_ratio'] = estimate
        desc[name, 'ratio_mse'] = np.square(1.-estimate)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    blocks = []
    for i in range(0, len(SEEDS), 16):
        blocks.append(trial(SEEDS[i:i+16]))
        if len(blocks) % 16 == 0:
            print(i+16, 'reference seeds', flush=True)
    result = summaries(*(np.concatenate(x) for x in zip(*blocks, strict=True)))
    verify(folder/'signed_calibration.csv', 252, SEEDS, *result, tolerance=1.e-8)
