"""Independently retest continuous width optimization at fixed total reduction."""
from continuous_width import main

TEST = range(552400, 560592)
RNG_SEED = 193

if __name__ == '__main__':
    main(TEST, RNG_SEED)
