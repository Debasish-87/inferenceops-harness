"""One process-wide deadline. Load, quality and server start all obey it."""
import math
import time
from contextlib import contextmanager

_deadline = math.inf


class TimeboxExceeded(RuntimeError):
    pass


def left() -> float:
    return _deadline - time.monotonic()


def check():
    if left() <= 0:
        raise TimeboxExceeded("timebox exceeded")


@contextmanager
def box(seconds: float):
    """Nested boxes can only shorten the deadline."""
    global _deadline
    previous = _deadline
    _deadline = min(previous, time.monotonic() + seconds)
    try:
        yield
    finally:
        _deadline = previous
