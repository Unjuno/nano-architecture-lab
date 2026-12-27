"""Independent replication of predicted quadratic assignment against shuffling."""
import sys
from functools import partial

from predicted_assignment import (BLOCK, METRICS as ORIGINAL, observations,
                                  policies as original, read_high, read_policy,
                                  read_thresholds, report, run, scores, simulate)

TEST = range(493600, 501792)
PRIMARY = 'predicted_minus_shuffle'
METRICS = (PRIMARY, *(metric for metric in ORIGINAL if metric != PRIMARY))
ORDER = tuple(ORIGINAL.index(metric) for metric in METRICS)


def policies(values, threshold, linear, quadratic):
    result = original(values, threshold, linear, quadratic)
    return tuple(result[i] for i in ORDER)


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 186)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with open(sys.argv[7], 'w', newline='') as pairs_out:
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out)
        run(TEST, reporter, batch_size=BLOCK, evaluator=simulate)
