"""Experiment 246 via triangular state histories, explicit value vectors and QR."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_innovation import forecasts
    from .verify_panels import verify
    from .verify_row_transport import cap, inputs, length2, times, transpose
else:
    from verify_innovation import forecasts
    from verify_panels import verify
    from verify_row_transport import cap, inputs, length2, times, transpose

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1256400, 1260496)
WIDTHS = (17, 24, 64, 256)
RATES = (.5, .9, 1.)
LAGS = (1, 8, 32, 128)


def project(basis, rows):
    return rows @ basis @ transpose(basis)


def cosine_guess(last, basis, value):
    # The reference has direct access to the last value and its projection.
    p = project(basis, last[..., None, :])[..., 0, :]
    a2 = length2(p)
    penalty = a2+2.*(1.-a2)/(value.shape[-1]-1)
    return np.clip((p*value).sum(-1)/penalty, -1., 1.), p


def proxy(h, basis, last, incoming):
    """Approximate h on the old row space and one extra measured inner product."""
    r, p = cosine_guess(last, basis, incoming)
    orth = last-p
    part = project(basis, h[..., None, :])[..., 0, :]
    missing = incoming-project(basis, incoming[..., None, :])[..., 0, :]
    scale = (orth*h).sum(-1)/length2(orth)
    correction = scale*(r-(p*incoming).sum(-1))
    limit = np.sqrt(length2(h-part)*length2(missing))
    correction = np.clip(correction, -limit, limit)
    return part+(correction/length2(missing))[..., None]*missing


def score(matrix, vectors, noise, target):
    # Independent spectral evaluation of the raw expectation and actual clipped loss.
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    if np.min(s[..., -1]/s[..., 0]) <= 1.e-12:
        raise ArithmeticError('rank changed')
    coordinates = vectors @ transpose(vt)
    truth = coordinates[..., -1:, :]
    results = []
    for sigma in (.03, .30):
        eig = s[..., None, :]**2+sigma**2
        response = s[..., None, :]/eig*coordinates
        risk = 1.+np.sum(eig*response**2-2*s[..., None, :]*truth*response, -1)
        estimate = response @ transpose(u) @ (matrix+sigma*noise)
        losses = length2(cap(estimate)-target[..., None, :])
        results.append(np.concatenate([risk, losses], -1).mean(0))
    return np.stack(results, 1)


def history(keys, values, noise, beta):
    t = np.arange(192)
    writes = np.where(t < 63, .5, np.where(t == 63, 1., beta))
    diff = (values-forecasts(keys, values, np.full(192, .995), writes))*writes[:, None]
    scale = .995**t
    columns = keys/scale[:, None]
    history_sum = transpose(columns[:, :64]) @ diff[:, :, :64]
    target = values[:, :, 63]
    tracked = np.repeat(target[..., None, :], 3, axis=-2)
    stats, sizes = [], []
    for i in range(64, 192):
        v = values[:, :, i]
        if beta != 1. and i > 64:
            tracked[..., 2, :] = proxy(tracked[..., 2, :], basis, values[:, :, i-1], v)
        history_sum += columns[:, i, :, None]*diff[:, :, i, None, :]
        state = history_sum*scale[i]
        # R is just projection onto span(rows of the new matrix, current value).
        # A single QR of the augmented matrix also supplies the basis for K.
        if beta == 1.:
            basis, _ = np.linalg.qr(transpose(state))
            projected = project(basis, tracked)
            extra = np.zeros((*projected.shape[:-2], 2))
            tracked = projected
        else:
            joint, _ = np.linalg.qr(np.concatenate([transpose(state), v[..., None]], -1))
            basis = joint[..., :-1]
            extra = (tracked[..., 1:, :] @ joint[..., -1:])[..., 0]**2
            tracked[..., :1, :] = project(basis, tracked[..., :1, :])
            tracked[..., 1:, :] = project(joint, tracked[..., 1:, :])
        if i-63 in LAGS:
            error = length2(tracked-target[..., None, :])
            sizes.append(np.concatenate([extra, error], -1).mean(0))
            vectors = np.concatenate([tracked, target[..., None, :]], -2)
            stats.append(score(state, vectors, noise[:, :, len(stats)], target))
    return np.stack(stats, 2), np.stack(sizes, 1)


def trial(seeds, widths=WIDTHS, rates=RATES):
    a, b = [], []
    for p in widths:
        bank = inputs(seeds, p)
        u, v = zip(*(history(*bank, rate) for rate in rates), strict=True)
        a.append(np.stack(u, 1))
        b.append(np.stack(v, 1))
    return np.stack(a, 1), np.stack(b, 1)


def summaries(data, diagnostics):
    expected, desc = {}, {}
    for i, width in enumerate(WIDTHS):
        for j, beta in enumerate(RATES):
            name = f'p={width} beta={beta:.1f}'
            for t, lag in enumerate(('all', *LAGS)):
                panel = diagnostics[:, i, j]
                rows = panel.mean(1) if not t else panel[:, t-1]
                for m, row in zip('outside_R outside_E missing_K missing_R missing_E'.split(), rows.T, strict=True):
                    desc[name+f' lag={lag}', m] = row
            for k, sigma in enumerate((.03, .30)):
                label = name+f' sigma={sigma:.2f}'
                values = data[:, i, j, k]
                for t, lag in enumerate(('all', *LAGS)):
                    rows = values[:, t-1] if t else values.mean(1)
                    for m, row in zip('risk_K risk_R risk_E risk_O loss_K loss_R loss_E loss_O'.split(),
                                      rows.T, strict=True):
                        desc[label+f' lag={lag}', m] = row
                if beta != 1.:
                    for kind, fields in zip(('risk', 'loss'), np.split(values, 2, -1), strict=True):
                        a, b, c, d = fields.mean(1).T
                        start = label+' '+kind+'_'
                        expected[start+'K_minus_R'] = a-b
                        expected[start+'K_minus_E'] = a-c
                        expected[start+'E_minus_R'] = c-b
                        if width > 17:
                            expected[start+'K_minus_O'] = a-d
                            expected[start+'R_minus_O'] = b-d
                            expected[start+'half'] = (a-b)-(a-d)/2.
    return expected, desc


def check(directory):
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 4 == 0:
            print(i+32, 'reference seeds', flush=True)
    data = [np.concatenate(arr) for arr in zip(*batches, strict=True)]
    verify(directory/'augmented_read.csv', 246, TEST, *summaries(*data), tolerance=1.e-7)


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
