#!/usr/bin/env python3
"""D96 exact integer replay for B05/B07 rolling-floor guards and B06 DecodeWindow.

No floats. All times in integer nanoseconds. Bounded loops only.
"""
from __future__ import annotations

W = 10_000_000_000
FLOOR = 400
RING = 400
CHUNK_MIN = 16
MIXED_GAP = 250_000_000
INF_WINDOW = 1 << 62


def steps_for_rate(owed: int, num: int, den: int):
    if num == 0 or den == 0:
        return None
    need = owed * den
    return (need + num - 1) // num


def len_ok(length: int, count: int) -> bool:
    return length <= FLOOR and length == (count if count < FLOOR else FLOOR)


def stream_health(ring: list[int], count: int, offer: int, now: int) -> str:
    if not len_ok(len(ring), count):
        return "Refused"
    if count < FLOOR and offer + W <= now:
        return "Overdue"
    for t in ring:
        if t < offer:
            return "Refused"
        if t + W <= now:
            return "Overdue"
    return "Clean"


def stream_t_max(ring: list[int], offer: int, count: int, b: int):
    if b == 0 or not len_ok(len(ring), count):
        return None
    newest = count + b
    best = None
    for j, t in enumerate(ring):
        due = t + W
        rank = count - len(ring) + j + FLOOR
        bound = due if rank < newest else due - 1
        best = bound if best is None else min(best, bound)
    if count < FLOOR:
        bound = offer + W - 1
        best = bound if best is None else min(best, bound)
    return best


def stream_debt_max(ring: list[int], offer: int, count: int, b: int,
                    rate_num: int, rate_den: int, c_cheap: int, margin: int):
    if (b == 0 or margin > W or not len_ok(len(ring), count)):
        return None
    newest = count + b
    best = None
    for j, t in enumerate(ring):
        k = count - len(ring) + j + FLOOR + 1
        owed = max(0, k - newest)
        steps = steps_for_rate(owed, rate_num, rate_den)
        if steps is None:
            return None
        charge = steps * c_cheap
        due = t + W
        if charge > due:
            return None
        bound = due - charge
        best = bound if best is None else min(best, bound)
    if count < FLOOR:
        owed = max(0, FLOOR - newest)
        steps = steps_for_rate(owed, rate_num, rate_den)
        if steps is None:
            return None
        charge = steps * c_cheap
        due = offer + W - margin
        if charge > due:
            return None
        bound = due - charge
        best = bound if best is None else min(best, bound)
    return best


def floor_feasible(c_cheap: int, num: int, den: int, margin: int) -> bool:
    steps = steps_for_rate(FLOOR, num, den)
    return steps is not None and steps * c_cheap + margin <= W


def rows_before(t_max, now: int, fixed: int, row: int, err: int) -> int:
    if row == 0 or t_max is None:
        return 0
    start = now + fixed + err
    if start >= t_max:
        return 0
    return (t_max - start) // row


def decide_debt(health: str, t_max, debt_max, certified: bool, rate_realized: bool,
                now: int, fixed: int, row: int, decode: int, err: int,
                cap: int, min_rows: int, step_budget: int, gap: int,
                c_cheap: int, num: int, den: int, margin: int,
                thrifty: bool = True):
    if health == "Refused" or t_max is None:
        return ("Refused", 0, "None")
    if health == "Overdue":
        return ("Violated", 0, "None")
    if certified:
        if not floor_feasible(c_cheap, num, den, margin):
            return ("Deny", 0, "None")
        if debt_max is None:
            return ("Deny", 0, "None")
    basis = "Certified" if (certified and rate_realized) else "Estimate"
    deadline = rows_before(t_max, now, fixed, row, err)
    debt = (rows_before(debt_max, now, fixed, row, err)
            if certified and debt_max is not None else deadline)
    g_rows = rows_before(now + gap, now, fixed, row, err)
    b_rows = rows_before(now + step_budget, now, fixed, row, err)
    rows = min(deadline, debt, g_rows, b_rows, cap)
    minr = max(min_rows, 1)
    if rows >= minr:
        return ("Grant", minr if thrifty else rows, basis)
    if now + decode + err <= t_max:
        return ("Defer", 0, basis)
    return ("Deny", 0, basis)


# Independent exact criterion (A67/check.rs form and brute-force window count).
def deadlines_hold(times: list[int], offer: int, stop: int,
                   k: int = FLOOR, width: int = W) -> bool:
    if offer + width <= stop and (len(times) < k or times[k - 1] >= offer + width):
        return False
    for i, t in enumerate(times):
        if t + width >= stop:
            continue
        if i + k >= len(times) or times[i + k] > t + width:
            return False
    return True


def min_window(times: list[int], offer: int, stop: int, width: int = W) -> int:
    if offer + width > stop:
        return INF_WINDOW
    starts = {offer}
    for t in times:
        s = t + 1
        if s >= offer and s + width <= stop:
            starts.add(s)
    best = INF_WINDOW
    for s in starts:
        c = sum(1 for t in times if s <= t < s + width)
        if c < best:
            best = c
    return best


def every_window(times: list[int], offer: int, stop: int, width: int = W) -> bool:
    return min_window(times, offer, stop, width) >= FLOOR


def check_trace(times: list[int], offer: int, stop: int):
    d = deadlines_hold(times, offer, stop)
    w = every_window(times, offer, stop)
    mw = min_window(times, offer, stop)
    return d, w, mw


# B06-patched DecodeWindow semantics.
class DecodeWindow:
    def __init__(self):
        self.step = 0
        self.last_ok = 0
        self.times: list[int] = []

    def begin_step(self, step: int):
        if self.last_ok + 1 != step:
            self.times.clear()
        self.step = step

    def record(self, at: int, count: int):
        count = min(count, FLOOR)
        expired = max(0, len(self.times) + count - FLOOR)
        if expired:
            del self.times[:expired]
        self.times.extend([at] * count)
        self.last_ok = self.step

    def record_if_active(self, step: int, at: int, count: int):
        if self.step == step:
            self.record(at, count)


def exhaustive_checker_control():
    # Small scaled trace/threshold sweep: exact criterion == brute-force window count.
    width, k = 4, 2
    checked = 0
    def multisets(end, n):
        out = []
        cur = [0] * n
        def go(i, start):
            if i == n:
                out.append(tuple(cur))
                return
            for v in range(start, end + 1):
                cur[i] = v
                go(i + 1, v)
        go(0, 0)
        return out
    for end in range(0, 7):
        for n in range(0, 7):
            for ts in multisets(end, n):
                starts = range(0, end - width + 1)
                least = min((sum(1 for t in ts if s <= t < s + width) for s in starts),
                            default=10**9)
                assert deadlines_hold(list(ts), 0, end, k, width) == (least >= k)
                checked += 1
    return checked


def scenario_progress_separation():
    """Certified floor-feasible service where B07 defers minimum chunks forever."""
    def run(c_cheap: int, actual_pure: int, err_bound: int, steps: int = 1200):
        decode_est = actual_pure  # actual pure step = decode_est + actual_err
        actual_err = 0
        # Keep c_cheap = decode_est + err_bound for certified planning.
        err_bound = c_cheap - decode_est
        assert err_bound >= 0
        fixed_ns = 2_000_000
        row_est = 1_000_000
        margin = 0
        # Stream D: offer token at 0, then 399 pure steps delivering 1 token each.
        ring = [0]
        visible = [0]
        now = 0
        offer_d = 0
        for _ in range(399):
            now += actual_pure
            ring.append(now)
            if len(ring) > FLOOR:
                ring.pop(0)
            visible.append(now)
        count = len(visible)
        # Cold stream C (16-row tail) arrives now; decodes={D}; mixed decision.
        cold_remaining = 16
        grants = 0
        deferrals = 0
        denied = 0
        for _ in range(steps):
            if cold_remaining > 0:
                health = stream_health(ring, count, offer_d, now)
                tmax = stream_t_max(ring, offer_d, count, 1)
                dmax = stream_debt_max(ring, offer_d, count, 1, 1, 1, c_cheap, margin)
                fixed = decode_est + fixed_ns + row_est  # n_dec=1
                dec = decide_debt(health, tmax, dmax, True, True, now, fixed, row_est,
                                  decode_est, err_bound, cold_remaining, cold_remaining,
                                  500_000_000, MIXED_GAP, c_cheap, 1, 1, margin)
                if dec[0] == "Grant":
                    rows = dec[1]
                    grants += 1
                    cold_remaining -= rows
                    dur = decode_est + fixed_ns + rows * row_est + actual_err
                else:
                    if dec[0] == "Defer":
                        deferrals += 1
                    else:
                        denied += 1
                    dur = decode_est + actual_err
            else:
                dur = decode_est + actual_err
            now += dur
            ring.append(now)
            if len(ring) > FLOOR:
                ring.pop(0)
            visible.append(now)
            count += 1
        d_ok, w_ok, mw = check_trace(visible, offer_d, now)
        return {
            "floor_feasible": floor_feasible(c_cheap, 1, 1, margin),
            "grants": grants,
            "deferrals": deferrals,
            "denied": denied,
            "cold_remaining": cold_remaining,
            "never_offered": 1 if cold_remaining > 0 else 0,
            "D_deadlines": d_ok, "D_window": w_ok, "D_minwin": mw,
        }

    # c=24.99ms: floor feasible (400*c=9.996s<=10s), no producer slack, min chunk
    # overhead 19ms > per-window slack 4ms -> never grants, floor still held.
    stuck = run(24_990_000, 24_990_000, 0)
    assert stuck["floor_feasible"] and stuck["grants"] == 0
    assert stuck["cold_remaining"] == 16 and stuck["never_offered"] == 1
    assert stuck["D_deadlines"] and stuck["D_window"] and stuck["D_minwin"] >= 400
    # Control A: cheaper certified c -> slack admits 16-row chunk immediately.
    fast = run(24_000_000, 24_000_000, 0)
    assert fast["floor_feasible"] and fast["grants"] >= 1 and fast["cold_remaining"] == 0
    assert fast["never_offered"] == 0
    # Negative control B: same certified c_cheap=24.99ms, faster actual pure steps
    # (producer slack 0.99ms) do NOT unlock a grant. The debt certificate reserves
    # future steps at c_cheap and the latest token's own +W deadline; slack relative
    # to now is W - steps_for_rate(FLOOR-b)*c_cheap regardless of past pure speed.
    faster = run(24_990_000, 24_000_000, 990_000)
    assert faster["floor_feasible"] and faster["grants"] == 0
    assert faster["cold_remaining"] == 16 and faster["never_offered"] == 1
    return {"stuck": stuck, "cheaper_control": fast,
            "faster_producer_still_stuck": faster}


def scenario_bursty_speculation():
    """Same producer cost c, past burst rate 2/step; future 2 vs 1 tokens/step."""
    c = 25_100_000  # 400*c = 10.04s > W; floor-infeasible at 1 token/step, feasible at rate 2
    assert not floor_feasible(c, 1, 1, 0)
    assert floor_feasible(c, 2, 1, 0)
    # Past: 200 steps x 2 tokens at time k*c (steps k=0..199), offer=0.
    past = []
    for k in range(200):
        past.extend([k * c, k * c])
    offer = 0
    now = 199 * c
    ring = past[-FLOOR:]
    count = len(past)
    rate = (2, 1)
    rate_realized = True
    b = 1  # guaranteed minimum current step
    g = stream_debt_max(ring, offer, count, b, rate[0], rate[1], c, 0)
    tmax = stream_t_max(ring, offer, count, b)
    health = stream_health(ring, count, offer, now)
    # Same decision state, certified label from realized past rate.
    fixed = c + 2_000_000 + 1_000_000  # decode + fixed + row*n_dec (n_dec=1)
    dec = decide_debt(health, tmax, g, True, rate_realized, now, fixed, 1_000_000,
                      c, 0, 512, CHUNK_MIN, 500_000_000, MIXED_GAP, c, 2, 1, 0)
    assert health == "Clean" and g is not None
    assert dec[0] == "Grant" and dec[2] == "Certified"
    grants_at_state = dec[1]

    def future_trace(per_step: int):
        times = list(past)
        t = now
        for _ in range(FLOOR):
            t += c
            times.extend([t] * per_step)
        # stop after the last step's finish (so windows ending at stop are checked).
        stop = t
        return times, stop

    good_times, stop_good = future_trace(2)
    bad_times, stop_bad = future_trace(1)
    good = check_trace(good_times, offer, stop_good)
    bad = check_trace(bad_times, offer, stop_bad)
    # Producer step durations/timestamps are identical; only delivery differs.
    assert stop_good == stop_bad
    assert good[0] and good[1] and good[2] >= FLOOR
    assert not bad[0] and not bad[1] and bad[2] < FLOOR
    return {
        "c": c, "debt_bound": g, "t_max": tmax, "decision": dec,
        "grant_rows": grants_at_state, "past_len": len(past),
        "stop": stop_bad, "control_min_window": good[2], "fault_min_window": bad[2],
        "control_deadlines": good[0], "fault_deadlines": bad[0],
    }


def scenario_producer_overshoot():
    """Producer upper-bound violation by 1ms at the exact debt boundary."""
    c = 24_500_000
    now = 399 * c  # 9.7755 s
    # Past 400 tokens spaced c, latest at now; all ring bills tie at absolute W.
    past = [j * c for j in range(FLOOR)]
    offer = 0
    ring = past[-FLOOR:]
    count = len(past)
    dmax = stream_debt_max(ring, offer, count, 1, 1, 1, c, 0)
    tmax = stream_t_max(ring, offer, count, 1)
    # 8 decoders: fixed = decode 24.5ms + fixed_ns 2ms + row*8 = 34.5ms.
    fixed = c + 2_000_000 + 8 * 1_000_000
    row = 1_000_000
    cap = 512
    assert stream_health(ring, count, offer, now) == "Clean"
    assert dmax == W and tmax == W
    rows = min(rows_before(dmax, now, fixed, row, 0),
               rows_before(now + MIXED_GAP, now, fixed, row, 0), cap)
    assert rows == 190
    upper = now + fixed + rows * row
    assert upper == W  # debt boundary exactly at 10s absolute
    # Control producer finish = upper -> future 399 cheap steps land exactly at due.
    control_final = upper + (FLOOR - 1) * c
    due_latest = now + W
    assert control_final == due_latest
    # Fault producer overshoots the certified upper bound by 1ms.
    fault_finish = upper + 1_000_000
    fault_final = fault_finish + (FLOOR - 1) * c
    assert fault_final == due_latest + 1_000_000
    times_control = past + [upper] + [
        upper + k * c for k in range(1, FLOOR)
    ]
    times_fault = past + [fault_finish] + [
        fault_finish + k * c for k in range(1, FLOOR)
    ]
    # Current-token + 399 future tokens = indices 400..799; stop = last finish.
    d_ok, w_ok, mw_ok = check_trace(times_control, offer, control_final)
    d_bad, w_bad, mw_bad = check_trace(times_fault, offer, fault_final)
    assert d_ok and w_ok and mw_ok >= FLOOR
    assert not d_bad and not w_bad and mw_bad < FLOOR
    return {
        "c": c, "now": now, "debt_max": dmax, "t_max": tmax,
        "fixed": fixed, "rows": rows, "upper_boundary": upper,
        "control_final": control_final, "due_latest": due_latest,
        "fault_finish": fault_finish, "fault_final": fault_final,
        "control_min_window": mw_ok, "fault_min_window": mw_bad,
        "control_deadlines": d_ok, "fault_deadlines": d_bad,
    }


def scenario_offer_censoring():
    # Actual trace: token0 (offer) at 0; tokens1..399 at 9s; token400 at W+1ns.
    offer = 0
    t_burst = 9_000_000_000
    t_late = W + 1
    visible = [0] + [t_burst] * 399 + [t_late]
    stop = t_late
    d_bad, w_bad, mw_bad = check_trace(visible, offer, stop)
    assert not d_bad and not w_bad and mw_bad == 399
    # Real DecodeWindow ring after 399 decode tokens (offer token never recorded):
    # visible count includes offer -> len=399, count=400 -> len_ok False/Refused.
    ring_no_offer = [t_burst] * 399
    health_real = stream_health(ring_no_offer, 400, offer, t_burst)
    debt_real = stream_debt_max(ring_no_offer, offer, 400, 1, 1, 1, 5_000_000, 0)
    assert health_real == "Refused" and debt_real is None
    # If integration re-bases offer to the first recorded decode token (9s),
    # count/len=399 is accepted and the 10s+1ns finish looks admissible.
    rebased_offer = t_burst
    health_rebased = stream_health(ring_no_offer, 399, rebased_offer, t_late)
    tmax_rebased = stream_t_max(ring_no_offer, rebased_offer, 399, 1)
    dec_rebased = decide_debt(health_rebased, tmax_rebased,
                              stream_debt_max(ring_no_offer, rebased_offer, 399, 1,
                                              1, 1, 5_000_000, 0),
                              True, True, t_burst, 7_000_000, 1_000_000,
                              5_000_000, 0, 512, CHUNK_MIN, 500_000_000, MIXED_GAP,
                              5_000_000, 1, 1, 0)
    assert health_rebased == "Clean"
    assert dec_rebased[0] != "Refused" and dec_rebased[0] != "Violated"
    # Once 400 decode tokens exist, len_ok passes again with the offer bill gone
    # from the last-400 ring, so the late token0 obligation is no longer visible
    # to stream_health even though the exact trace violates.
    ring_after_full = [t_burst] * 399 + [t_late]
    health_after_full = stream_health(ring_after_full, 401, offer, t_late)
    assert health_after_full == "Clean"
    # Control: record offer token in ring; at the same pre-token400 decision state
    # (count=400, len=400, ring starts at offer) t_max is exactly offer+W and a
    # finish at W+1ns has zero admissible rows.
    ring_with_offer = [0] + [t_burst] * 399
    health_ctrl = stream_health(ring_with_offer, 400, offer, t_burst)
    tmax_ctrl = stream_t_max(ring_with_offer, offer, 400, 1)
    fixed_ctrl = 8_000_000
    rows_ctrl = rows_before(tmax_ctrl, t_burst, fixed_ctrl, 1_000_000, 0)
    max_finish = t_burst + fixed_ctrl + rows_ctrl * 1_000_000
    assert health_ctrl == "Clean" and tmax_ctrl == W
    assert max_finish <= W < max_finish + 1_000_000 and t_late > W
    return {
        "exact_deadlines": d_bad, "exact_min_window": mw_bad,
        "real_window_health": health_real, "real_debt": debt_real,
        "health_after_full_ring": health_after_full,
        "rebased_offer": rebased_offer, "rebased_decision": dec_rebased,
        "control_tmax": tmax_ctrl, "control_rows": rows_ctrl,
        "control_max_finish": max_finish,
    }


def scenario_missed_step_active_set():
    # Missed step / B06 gap clear loses the 400-token obligation history.
    c = 5_000_000
    win = DecodeWindow()
    times = []
    for step in range(1, 401):
        win.begin_step(step)
        at = (step - 1) * c
        win.record(at, 1)
        times.append(at)
    assert len(win.times) == 400 and win.last_ok == 400
    # Step 401 has no participation/record; next participation step 402 clears.
    win.begin_step(402)
    cleared = len(win.times) == 0
    win.record(10_000_001_000, 1)
    after_clear = list(win.times)
    # Exact trace adding a token 1ms after the 10s deadline is a real violation.
    late = 10_000_001_000
    trace_times = times + [late]
    d_bad, w_bad, mw_bad = check_trace(trace_times, 0, late)
    assert cleared and after_clear == [late]
    assert not d_bad and not w_bad and mw_bad < FLOOR
    # B07 fed actual visible count (401) and cleared ring length 1 -> Refused.
    health_after = stream_health(after_clear, 401, 0, late)
    assert health_after == "Refused"
    # If count is reset with the ring, old obligations disappear and it looks clean.
    health_reset = stream_health(after_clear, 1, late, late)
    assert health_reset == "Clean"
    # Control: preserve history across the missed step; exact t_max/health catches it.
    ring_ctrl = times[:]  # last 400 timestamps before the late token
    health_ctrl = stream_health(ring_ctrl, 400, 0, late)
    tmax_ctrl = stream_t_max(ring_ctrl, 0, 400, 1)
    rows_ctrl = rows_before(tmax_ctrl, late, 7_000_000, 1_000_000, 0)
    assert health_ctrl == "Overdue" and rows_ctrl == 0

    # Slot-cap active-set omission: D2 is live with 399 tokens (offer 0, token0 at 0,
    # tokens1..398 at now=9.985s), D1 is a healthy full-ring decoder. Input cold=16.
    now = 9_985_000_000
    dec_cost = c
    fixed_ns = 2_000_000
    row = 1_000_000
    # D2
    ring_d2 = [0] + [now] * 398
    count_d2 = 399
    health_d2 = stream_health(ring_d2, count_d2, 0, now)
    tmax_d2 = stream_t_max(ring_d2, 0, count_d2, 1)
    dmax_d2 = stream_debt_max(ring_d2, 0, count_d2, 1, 1, 1, c, 0)
    assert health_d2 == "Clean" and tmax_d2 == 10_000_000_000 - 1
    assert dmax_d2 == 10_000_000_000 - c
    # D1 full ring at now with 5ms spacing, offer 0.
    ring_d1 = [now - (399 - j) * c for j in range(400)]
    assert ring_d1[0] >= 0
    health_d1 = stream_health(ring_d1, 400, 0, now)
    tmax_d1 = stream_t_max(ring_d1, 0, 400, 1)
    dmax_d1 = stream_debt_max(ring_d1, 0, 400, 1, 1, 1, c, 0)
    assert health_d1 == "Clean" and tmax_d1 is not None and dmax_d1 is not None
    # Decision including D2 (n_dec=2): fixed=decode+2+row*2=9ms; rows<16 -> Defer.
    fixed2 = dec_cost + fixed_ns + 2 * row
    rows_d2 = min(rows_before(tmax_d2, now, fixed2, row, 0),
                  rows_before(dmax_d2, now, fixed2, row, 0))
    assert rows_d2 < CHUNK_MIN
    dec_incl = decide_debt(health_d2, tmax_d2, dmax_d2, True, True, now, fixed2, row,
                           dec_cost, 0, 16, 16, 500_000_000, MIXED_GAP, c, 1, 1, 0)
    assert dec_incl[0] == "Defer"
    # Decision omitting D2 (n_dec=1): D1 grants 16 rows; mixed finishes at +23ms.
    fixed1 = dec_cost + fixed_ns + row
    dec_omit = decide_debt(health_d1, tmax_d1, dmax_d1, True, True, now, fixed1, row,
                           dec_cost, 0, 16, 16, 500_000_000, MIXED_GAP, c, 1, 1, 0)
    assert dec_omit[0] == "Grant" and dec_omit[1] == 16
    finish = now + dec_cost + fixed_ns + 16 * row  # sim2 mixed duration (n_dec term omitted)
    assert finish > tmax_d2
    # D2 visible trace: no token delivered in the mixed step; window [0,10s) fails.
    d2_visible = [0] + [now] * 398
    d2_bad = check_trace(d2_visible, 0, finish)
    assert not d2_bad[0] and not d2_bad[1]
    # Control: if D2 participates in the pure step instead, 5ms finishes before due.
    pure_finish = now + dec_cost
    assert pure_finish < tmax_d2
    return {
        "cleared": cleared, "after_clear_len": len(after_clear),
        "exact_violates": (d_bad, w_bad, mw_bad),
        "health_count401": health_after, "health_reset": health_reset,
        "control_health": health_ctrl, "control_rows": rows_ctrl,
        "slot_D2_tmax": tmax_d2, "slot_D2_debt": dmax_d2,
        "slot_rows_included": rows_d2, "slot_dec_included": dec_incl,
        "slot_dec_omitted": dec_omit, "slot_finish": finish,
        "slot_control_pure_finish": pure_finish,
        "slot_exact_violates": d2_bad,
    }


def scenario_initial_empty_never_started():
    c = 5_000_000
    # Startup equality: offer=0; 399 tokens at W-1ns; next token at W inclusive.
    offer = 0
    t_burst = W - 1
    ring = [t_burst] * 399
    count = 399
    b = 1
    dmax = stream_debt_max(ring, offer, count, b, 1, 1, c, 0)
    tmax = stream_t_max(ring, offer, count, b)
    assert dmax == W and tmax == W - 1
    # Exact trace with token399 at W fails the first window (399 tokens in [0,W)).
    trace = [t_burst] * 399 + [W]
    d_bad, w_bad, mw_bad = check_trace(trace, offer, W)
    assert not d_bad and not w_bad and mw_bad == 399
    # Strict correction (due-1) would reject finish W; all 400 at W-1 hold.
    strict_bound = W - 1
    trace_ok = [W - 1] * 400
    d_ok, w_ok, mw_ok = check_trace(trace_ok, offer, W)
    assert d_ok and w_ok and mw_ok >= 400
    # Never-started admission: B07 evaluates only offered streams; a cold stream
    # with no offer has violated=0 and min_window=0 under that filter.
    never_offered = True
    evaluated = not never_offered
    violated_filtered = 0 if not evaluated else 1
    assert violated_filtered == 0
    # Binding correction requires offer + first token eventually; a window from
    # admission shows 0 tokens.
    assert min_window([], 0, 2 * W) == 0
    return {
        "debt_max_at_equality": dmax, "t_max_strict": tmax,
        "exact_rejects_equality": (not d_bad, not w_bad, mw_bad),
        "strict_control_passes": (d_ok, w_ok, mw_ok),
        "strict_bound": strict_bound,
        "never_offered_filtered_violations": violated_filtered,
        "never_offered_admission_min_window": 0,
    }


def main():
    swept = exhaustive_checker_control()
    results = {
        "checker_sweep_pairs": swept,
        "progress": scenario_progress_separation(),
        "bursty": scenario_bursty_speculation(),
        "offer": scenario_offer_censoring(),
        "producer_overshoot": scenario_producer_overshoot(),
        "missed_active": scenario_missed_step_active_set(),
        "initial_never": scenario_initial_empty_never_started(),
    }
    import json
    def clean(obj):
        if obj == INF_WINDOW:
            return None
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj
    print(json.dumps(clean(results), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
