"""Single-stream experiment 216 readout for the calibrated schedules only."""
from functools import cache
from pathlib import Path

from length_exchange import load_reference
from marked_gate import DIM, LAGS, MARK
from predicted_memory import _TraceMemory
from projection_limit import SIGMAS
from timed_read import timed_read
from trace_gates import CASES


@cache
def _reference():
    """All streams share the 32 moments. They never depend on the live examples."""
    with Path(__file__).with_name('length_reference.csv').open() as source:
        moments = load_reference(source)
    moments.setflags(write=False)
    return moments


class TimedMemory(_TraceMemory):
    """Mark write 64 automatically. Hold just one trace and one product per sequence.

    The first 63 writes use (alpha, beta) = (.995, .5). Write 64 uses (.995, 1).
    The remaining ones use the supplied pair. Use a fresh batch for a new mark.
    """
    def __init__(self, batch, *, retention, writing):
        try:
            self._schedule = tuple((a, b) for _, a, b in CASES).index((retention, writing))
        except ValueError:
            raise ValueError('uncalibrated post-mark rates') from None
        super().__init__(batch, DIM, DIM)
        self._count = 0

    @property
    def lag(self):
        """None before write 64, zero at the mark, then the number of subsequent writes."""
        return None if self._count <= MARK else self._count-MARK-1

    def write(self, key, value):
        _, alpha, beta = CASES[self._schedule]
        if self._count <= MARK:
            alpha = .995
            beta = 1. if self._count == MARK else .5
        _, prediction = self._advance(key, value, alpha, beta, self._count == MARK)
        self._count += 1
        return prediction

    def recall(self, *, sigma, noise=None):
        """Use sigma to select the reference. Pass the additive matrix already scaled.

        No random noise is generated here. Omitting noise reads the clean state
        with the same calibration. This query does not alter subsequent writes.
        """
        if self.lag not in LAGS or sigma not in SIGMAS:
            raise ValueError('query requires a calibrated lag and noise level')
        b = _reference()[self._schedule, SIGMAS.index(sigma), LAGS.index(self.lag)]
        return timed_read(self._observed(noise), self.trace.direction, b,
                          lag=self.lag, beta=CASES[self._schedule][2], sigma=sigma)
