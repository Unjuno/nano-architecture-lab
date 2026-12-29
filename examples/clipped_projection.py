"""Run python -m examples.clipped_projection. A finite distribution with a ranking reversal."""
import numpy as np

from moment_projection import project


def run():
    # Unit target. States 1/2 and 2 have probabilities .8 and .2.
    # Independent observation noise has two equiprobable values +/-.1.
    prob = np.array([.4, .4, .1, .1])
    state = np.array([.5, .5, 2., 2.])
    noise = np.array([-.1, .1, -.1, .1])
    m = prob @ (state*state)
    candidate = 2.
    repaired = project([[m]], [candidate], .1).feasible.item()
    x = np.array([candidate, repaired])/(m+.01)
    output = (state+noise)[:, None]*x
    raw = prob @ (output-1.)**2
    clipped = prob @ (np.clip(output, -1., 1.)-1.)**2
    return x, raw, clipped


if __name__ == '__main__':
    x, raw, clipped = run()
    for name, code, risk, final in zip(('元の係数', '射影後'), x, raw, clipped, strict=True):
        print(f'{name}　係数 {code:.6f}　制限前 {risk:.6f}　制限後 {final:.6f}')
