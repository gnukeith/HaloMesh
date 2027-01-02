"""Offline witnesses, integer microseconds. No Rust execution or hardware model."""
from itertools import combinations_with_replacement

W, K, GAP = 10_000_000, 400, 250_000


def deadlines(times, stop, k=K, width=W):
    if stop >= width and (len(times) < k or times[k-1] >= width):
        return False
    return all(t + width >= stop or
               (i+k < len(times) and times[i+k] <= t+width)
               for i, t in enumerate(times))


def count(times, start, width=W):
    return sum(start <= t < start+width for t in times)


def exhaustive():
    # Integer times imply all membership changes lie at integer starts.
    # Check the points and a representative midpoint of every open cell.
    checked = 0
    for end in range(9):
        for n in range(9):
            for ts in combinations_with_replacement(range(end+1), n):
                least = min((count(ts, s/2, 4) for s in range(2*(end-4)+1)), default=9)
                for k in range(1, 5):
                    assert deadlines(ts, end, k, 4) == (least >= k), (ts, end, k)
                    checked += 1
    print("small trace / threshold pairs", checked)


def grant(times, now, decode, row, tx):
    # scheduler.rs 693-744, 756-779, 794-840 restricted to one decoder,
    # cold chosen, tool reserved, age zero, budget 250ms and cap 512.
    assert 0 <= len(times) <= K and row > 0 and 100 <= tx <= K*100
    fixed = decode + 2000 + row
    minimum = fixed + 16*row

    def steps(k):
        return (100*k + tx-1)//tx

    tool = max(minimum, min(fixed+512*row, GAP-minimum,
                            minimum + max(0, W-minimum*steps(K))//2))
    extra = tool-minimum
    if minimum*steps(K) + 2*extra > W or minimum+tool > GAP:
        return None

    def left(elapsed, k):
        j = steps(k)
        return max(0, W-elapsed-minimum*j-extra*min(j, 2))

    missing = K-len(times)
    pace = min(GAP, W*tx//(K*100))
    slack = pace if missing else GAP
    if times:
        slack = max(0, slack-(now-times[-1]))
        if missing:
            slack = min(slack, left(now-times[0]+pace, missing-1))
    for i, t in enumerate(times):
        slack = min(slack, left(now-t, missing+i))
    rows = min(512, max(0, min(GAP-tool, slack)-fixed)//row)
    return rows if rows >= 16 else None


def guard(ts, upper, b, p=20_000, margin=1_000):
    # Only unpaid bills, with original absolute ranks. Offer at zero.
    n = len(ts)
    if n < K and upper + max(0, K-n-b)*p > W-margin:
        return False
    return all(upper + max(0, i+K+1-n-b)*p <= t+W
               for i, t in enumerate(ts[-K:], start=max(0, n-K)))


def first_mixed(delay):
    ring = []
    now = delay
    for _ in range(K):
        rows = grant(ring, now, 6000, 1000, 100)
        assert rows == 16
        now += 9000 + rows*1000
        assert len(ring) < K and (not ring or now-ring[-1] <= GAP)
        ring.append(now)
    ts = [0] + ring
    assert deadlines(ts, now) == (delay == 0)
    assert guard(ts[:-1], now, 1) == (delay == 0)
    print("400 accepted grants, delay", delay, "window count", count(ts, delay))


def transition():
    # Pure steps after mixed skip record_if_active. Next begin_step clears.
    ts = [25_000*i for i in range(K)]
    now = 9_976_000
    rows = grant([], now, 10_000, 250, 100)
    assert rows == 51 and grant(ts, now, 10_000, 250, 100) is None
    finish = now + 12_250 + rows*250
    assert finish == 10_001_000
    assert guard(ts, finish-1000, 1) and not guard(ts, finish, 1)
    assert not deadlines(ts+[finish], finish+1000)
    assert deadlines(ts+[W], finish+1000)
    assert count(ts+[finish], 1000) == 399
    print("transition rows", rows, "finish", finish, "window count", count(ts+[finish], 1000))


def burst_drop():
    # Full ring even before the decision. Four tokens expire at 10 s.
    ts = [100_000*(i//4) for i in range(K)]
    now, tx = 9_954_350, 400
    assert grant(ts, now, 8000, 25, tx) == 512
    assert not guard(ts, now+22_825, 1, p=8000)
    for expected in (512, None, None, None):
        rows = grant(ts[-K:], now, 8000, 25, tx)
        assert rows == expected
        now += 8000 if rows is None else 10_025 + 25*rows
        ts.append(now)
        tx = (9*tx+100)//10
    assert now == W+1175 and count(ts, 1175) == 399
    assert not deadlines(ts, now)
    control = ts[:K] + [ts[K]]*4
    assert deadlines(control, now)
    print("full ring, burst loss, last four times", ts[-4:], "window count", count(ts, 1175))


def edges():
    assert grant([], 0, 10_000, 250, 400) == 351
    assert grant([], 0, 70_400, 1390, 100) is None
    assert deadlines([], W-1) and not deadlines([], W)
    assert not deadlines([1]*399+[W], W)
    assert deadlines([0]*K, W) and not deadlines([0]*K, W+1)
    # All four simultaneous expiries need replacement, even if one arrives on time.
    ts = [100_000*(i//4) for i in range(K)]
    assert deadlines(ts+[W]*4, W+1)
    assert not deadlines(ts+[W]*3, W+1)
    assert guard(ts, W, 4) and not guard(ts, W, 3)
    assert guard([], 1_999_000, 0) and not guard([], 1_999_001, 0)
    print("startup, terminal, tied bursts, zero credit, warm/fresh controls passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    edges()
    first_mixed(0)
    first_mixed(1000)
    transition()
    burst_drop()
    exhaustive()
