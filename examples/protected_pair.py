"""One incoming write nearly parallel to a protected query. No research files needed."""
import numpy as np

from guarded_write import capped, step


def run(alignment):
    if not abs(alignment) < 1.:
        raise ValueError('expected noncollinear keys')
    anchor = np.array([[1., 0.]])
    state = np.array([[[1., 0., 0.], [0., 1., 0.]]])
    key = np.array([[alignment, np.sqrt(1.-alignment**2)]])
    value = np.array([[0., 0., 1.]])
    eps = value-(key[:, None] @ state)[:, 0]
    exact = capped(key, anchor, None)
    limited = capped(key, anchor)
    result = step(state, key, value, anchor)
    answers = {}
    for name, z in [('normal', key), ('exact', exact), ('limited', limited), ('uniform', result.direction)]:
        delta = z[..., None]*eps[:, None]
        after = state+delta
        if name == 'uniform':
            np.testing.assert_allclose(result.state, after)
        change = (anchor[:, None] @ delta)[0, 0]
        current = (key[:, None] @ after)[0, 0]-value[0]
        answers[name] = (np.sum(change**2), np.sum(current**2), np.sum(delta**2)/np.sum(eps**2))
    return answers


if __name__ == '__main__':
    print('alignment method    protected error   incoming error   relative squared change')
    for a in [.5, .93, .99, .9999]:
        for label, (mark, new, gain) in run(a).items():
            print(f'{a:9.4f} {label:9} {mark:15.6f}  {new:15.6f}  {gain:24.6f}')
