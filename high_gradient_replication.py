"""Independent replication of the high-endpoint slope ordering in experiment 180."""
from high_gradient_rank import main

TEST = range(451600, 459792)
RNG_SEED = 181

if __name__ == '__main__':
    main(TEST, RNG_SEED)
