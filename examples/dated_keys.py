"""Run python -m examples.dated_keys to compare multiplying with repeating."""
import numpy as np

from dated_sketch import DatedSketch, amplify
from key_sketch import KeySketch


def run():
    x = np.array([[1., 0., 0.]])
    y = np.array([[.5, np.sqrt(.75), 0.]])
    anchor = np.array([[0., 0., 1.]])
    empty = KeySketch.empty(1, 3, 1)
    prefix = empty.append(x).append(y)
    scaled = amplify(prefix, 2)
    copies = empty.append(x).append(x).append(y).append(y)
    split = DatedSketch.start(prefix, 1).append(x)
    # Final weights 4:1 can be imposed as a multiplicity or a fixed share.
    return np.concatenate([method.direction(x, anchor)
                           for method in (scaled, copies, split.combined(copies=2),
                                          split.combined(share=.8))])


if __name__ == '__main__':
    for name, row in zip(('一括で2倍', '各2回', '指定前を2倍', '指定前80%'), run(), strict=True):
        print(f'{name}　{row[0]:+.6f}　{row[1]:+.6f}　{row[2]:+.6f}')
