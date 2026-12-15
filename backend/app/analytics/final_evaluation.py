"""Shared resource measurement and ordered event comparison; historical parity preserved."""

import threading
import time
from contextlib import contextmanager

import psutil


@contextmanager
def resources():
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def poll():
        while not stop.wait(0.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    started = time.perf_counter()
    result = {}
    try:
        yield result
    finally:
        stop.set()
        sampler.join()
        result.update(
            runtime=time.perf_counter() - started,
            memory_peak=peak[0],
            memory_measure="process RSS sampled 50ms, includes runtime; not model-exclusive",
        )


def event_match(a, b):
    """Chronological one-to-one match on positive interval overlap, no trigger tolerance.

    Both event collections are internally disjoint. Earliest feasible greedy matching
    is maximum cardinality for these ordered disjoint intervals. Total temporal overlap
    is separately the intersection of unions (including unmatched split intervals).
    """
    a = sorted(a, key=lambda e: e["start_s"])
    b = sorted(b, key=lambda e: e["start_s"])
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        if a[i]["end_s"] <= b[j]["start_s"]:
            i += 1
        elif b[j]["end_s"] <= a[i]["start_s"]:
            j += 1
        else:
            pairs.append((a[i], b[j]))
            i += 1
            j += 1
    i = j = 0
    seconds = 0
    while i < len(a) and j < len(b):
        seconds += max(0, min(a[i]["end_s"], b[j]["end_s"]) - max(a[i]["start_s"], b[j]["start_s"]))
        if a[i]["end_s"] <= b[j]["end_s"]:
            i += 1
        else:
            j += 1
    return pairs, seconds
