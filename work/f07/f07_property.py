"""F07 property check: is the count bound sound when every stated rounding
assumption holds exactly? Synthetic, seeded, no archive."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from delivery_bounds import SECOND, WINDOW, overlap  # noqa: E402
from f07_blind import case, client_row  # noqa: E402

ROUNDS = 20000
rng = random.Random(20261230)
bad_lower = bad_windows = bad_count = rejected = 0
worst_excess = 0
for _ in range(ROUNDS):
    n = rng.choice([2, 3, 4, 8])
    rows, intervals, durations = [], [], []
    base = rng.randrange(0, 5 * SECOND)
    for _i in range(n):
        start = base + rng.randrange(0, 30 * SECOND)
        ttft_ns = rng.randrange(0, 3 * SECOND)
        first = start + ttft_ns
        span = rng.randrange(WINDOW, 60 * SECOND)
        end = first + span + rng.randrange(0, SECOND)
        tokens = rng.randrange(400, 1200)
        # every reported value is the documented rounding of the true value
        row = client_row(start=start, first_event=first, end=end, duration_s=round(span / SECOND, 2),
                         tokens=tokens,
                         ttft_ms=round(ttft_ns / 10**6, 2),
                         decode_s=round((end - first) / SECOND, 4),
                         rate=round((tokens - 1) / ((end - first) / SECOND), 2))
        rows.append(row)
        intervals.append((first, span))
        durations.append(round(span / SECOND, 2))
    try:
        res = overlap(case(rows, durations))
    except ValueError:
        rejected += 1
        continue
    true_lo = max(i[0] for i in intervals)
    true_hi = min(i[0] + i[1] for i in intervals)
    true_common = max(0, true_hi - true_lo)
    if res["common_min_ns"] > true_common:
        bad_lower += 1
        worst_excess = max(worst_excess, res["common_min_ns"] - true_common)
    true_w = true_common // WINDOW
    if res["windows"] > true_w:
        bad_windows += 1
    # every floor finding the audit reports must also be forced by the truth:
    # flagged row i means tokens_i < 400 * windows <= 400 * true_w
    for row, bound in zip(rows, res["worst_count_upper"]):
        if bound is not None and bound < 400:
            if not row["completion_tokens"] < 400 * true_w:
                bad_count += 1

print(f"rounds={ROUNDS} rejected_by_audit={rejected}")
print(f"common_min_ns above truth: {bad_lower} (worst excess {worst_excess} ns)")
print(f"windows above truth: {bad_windows}")
print(f"floor findings not implied by the truth: {bad_count}")
assert bad_lower == bad_windows == bad_count == 0
assert rejected == 0
print("OK: with the documented roundings and ttft == first content event, "
      "reported lower <= true common interval in every sampled case")
