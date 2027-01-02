"""Independent re-derivation of the rolling criterion, in another language.

Re-implements the semantics of cycle/a67/check.py (`deadlines`, `count`) from the
source read in this lane, and checks the verdicts this lane's Rust checkers emitted.
The candidate window starts here are half-integers, as a67 uses them; the Rust side
samples integer starts only. Agreement across two different candidate sets is the
point: neither implementation can pass by sharing the other's sampling.

Usage: python3 xcheck.py work/b07/out/criterion_vectors.txt
"""
import sys

WIDTH = 4


def deadlines(times, stop, k):
    if stop >= WIDTH and (len(times) < k or times[k - 1] >= WIDTH):
        return False
    return all(
        t + WIDTH >= stop or (i + k < len(times) and times[i + k] <= t + WIDTH)
        for i, t in enumerate(times)
    )


def count(times, start):
    return sum(1 for t in times if start <= t < start + WIDTH)


def least_window(times, stop):
    """A67's minimum window count, or None when no window fits."""
    starts = range(2 * (stop - WIDTH) + 1)
    if len(starts) == 0:
        return None
    return min(count(times, s / 2) for s in starts)


def main(path):
    rows = 0
    deadline_mismatch = 0
    window_mismatch = 0
    window_compared = 0
    with open(path, "r", encoding="ascii") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            csv, end, k, d, w = line.split("|")
            times = [int(x) for x in csv.split(",")] if csv else []
            end = int(end)
            k = int(k)
            rows += 1
            if deadlines(times, end, k) != (d == "true"):
                deadline_mismatch += 1
                if deadline_mismatch <= 5:
                    print("DEADLINE MISMATCH", times, end, k, d)
            least = least_window(times, end)
            if least is not None:
                window_compared += 1
                if (least >= k) != (w == "true"):
                    window_mismatch += 1
                    if window_mismatch <= 5:
                        print("WINDOW MISMATCH", times, end, k, w, least)
    print(f"rows={rows} window_rows={window_compared}")
    print(f"deadline_mismatch={deadline_mismatch} window_mismatch={window_mismatch}")
    if deadline_mismatch or window_mismatch:
        raise SystemExit(1)
    print("independent cross-check: PASS")


if __name__ == "__main__":
    main(sys.argv[1])