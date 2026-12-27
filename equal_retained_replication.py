"""Replicate the observed increase in error after equalizing positive widths."""
from equal_retained import main

TEST = range(535600, 543792)
RNG_SEED = 191

if __name__ == '__main__':
    main(TEST, RNG_SEED)
