#!/usr/bin/env python3
"""F06 microbenchmark of the two changed hot steps at vocabulary 200,000.

usage: microbench.py <dir>
Reports the best of N iterations (best case isolates pure CPU work from the
scheduling noise of a shared core).
"""
import inspect
import math
import random
import sys
import time

target = sys.argv[1]
sys.path.insert(0, target)
import replay_gate as rg

VOCAB = 200_000
rng = random.Random(7)
raw = [math.log(rng.random()) for _ in range(VOCAB)]
total = math.fsum(math.exp(v) for v in raw)
shift = math.log(total)
probabilities = [math.exp(v - shift) for v in raw]
support = set(range(VOCAB))
sampling = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.1}

fixed = "left_shift" in inspect.signature(rg._distribution_metrics).parameters
has_filter = hasattr(rg, "_min_p_filter")


def best(fn, iterations=7):
    times = []
    for _ in range(iterations):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    times.sort()
    return times[0], times[len(times) // 2]


def min_p_step():
    if has_filter:
        return rg._min_p_filter(probabilities, support, 0.1)
    threshold = max(raw) + math.log(0.1)
    return {i for i in support if raw[i] >= threshold}


def metrics_step():
    if fixed:
        return rg._distribution_metrics(
            raw, 0, raw, 0, VOCAB, sampling, sampling, shift, shift
        )
    return rg._distribution_metrics(raw, 0, raw, 0, VOCAB, sampling, sampling)


min_p_best, min_p_median = best(min_p_step)
met_best, met_median = best(metrics_step)
print("min_p step   best=%.4fs median=%.4fs | metrics step best=%.4fs median=%.4fs"
      % (min_p_best, min_p_median, met_best, met_median))