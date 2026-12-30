"""Inspect the local effect of flipping the fourth read on a single fixed history."""
import numpy as np

from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from loss_curvature import curvature, prediction
from noise_location import Location
from noise_regret import protected_history


def history(seeds, angle):
    state, archive, key, anchor, _ = protected_history(series(seeds, 0, 16, angle))
    return Profile.create(state, archive, key, anchor, alpha=ALPHA,
                          corr=np.array(CORRS)[None, :, None])


def predict(profile, sigma):
    v = sigma**2
    model = Location.create(profile, v)
    g = curvature(model, .45*v, model.optima(.45*v))
    return prediction(g, .45*v, .1*v, 8, 16)


if __name__ == '__main__':
    print('Predicted D minus F in millionths, conditional on key sequence 1700')
    print('angle   corr  sigma     matched     crossed       known  interaction')
    for angle in ANGLES:
        profile = history([1700], angle)
        for sigma in (.50, 1.):
            values = np.stack(predict(profile, sigma), -1)[0]
            for corr, row in zip(CORRS, values, strict=True):
                print(f'{angle:5.2f} {corr:+6.1f} {sigma:6.2f}'+''.join(
                    f'{x:+12.5f}' for x in row*1.e6))
