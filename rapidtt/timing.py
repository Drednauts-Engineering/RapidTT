"""Optional host timings. A span always uses the clock of a single process."""
from time import perf_counter_ns


def start(record):
    return perf_counter_ns() if record is not None else 0


def mark(record, key, since):
    if record is None:
        return 0
    now = perf_counter_ns()
    record[key] = now - since
    return now
