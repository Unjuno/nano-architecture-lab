"""Where the unit-response boundary lies with measurement and residual noise."""
import numpy as np

from examples.noise_budget import example
from noise_location import Location


def closed_form(write):
    w = np.asarray(write, float)
    if not ((w >= 0.) & (w <= 1.)).all():
        raise ValueError('split must be between zero and one')
    product = 1.-w*w
    scale = np.divide(.25, np.sqrt(product), out=np.full_like(w, np.inf), where=product > 0.)
    y = np.sqrt(np.clip(scale-1./16., 0., 1.))
    return y, y/((1.+w)*(1./16.+y*y))


def compare():
    problem = Location.create(example())
    write = np.array([0., .25, .5, .6, .75, 1.])
    joint, capped = problem.optima(write, bounded=True)
    np.testing.assert_allclose([joint.gate, joint.response], closed_form(write),
                               rtol=0., atol=1.e-10)
    delta = problem.value(capped, write)-problem.value(joint, write)
    return np.stack((write, joint.gate, joint.response, delta), 1)


if __name__ == '__main__':
    print('write     gate      response  cost of cap')
    for row in compare():
        print('  '.join(f'{x:.6f}' for x in row))
    action, w, bound = Location.create(example()).minimax()
    print(f'minimax split {w:.6f}, gate {action.gate:.6f}, response {action.response:.6f}')
    print(f'minimum worst regret {bound:.6f}')
