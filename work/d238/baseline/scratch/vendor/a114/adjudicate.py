"""Independent D1 synthetic comparison predicates. All nanoseconds are local."""
from bisect import bisect_left
from hashlib import sha256
from itertools import pairwise
import json

SECOND = 1_000_000_000
WINDOW = 10 * SECOND
EVENTS = "98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d"
MANIFEST = "50422c5448f029e3f25bc9b2fed4052a5daf6935cd968c91401e0501092a824e"


class Invalid(ValueError):
    """Incomplete or inconsistent evidence. Discard the comparison."""


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def delivery(ticks, start, end, width=WINDOW):
    require(all(type(x) is int for x in (start, end, width)) and
            0 <= start < end and width > 0, "interval")
    require(all(type(t) is int and start <= t < end for t in ticks) and
            all(a <= b for a, b in pairwise(ticks)), "delivery order")
    last = end - width
    # Counts can only drop immediately after a tick exits on the left.
    edges = {start, last} | {t + 1 for t in ticks if t < last}
    floor = min(bisect_left(ticks, t + width) - bisect_left(ticks, t)
                 for t in edges) if start <= last else None
    gaps = sorted(b - a for a, b in pairwise(ticks))
    return dict(floor=floor, censored=floor is None,
                p99_ns=gaps[(99 * len(gaps) - 1) // 100] if gaps else None,
                stall_ns=max(b - a for a, b in pairwise((start, *ticks, end))),
                rate_ok=len(ticks) * SECOND >= 40 * (end - start))


STEPS = 220
TOKENS = 2 * STEPS
ROWS = 2 * (8 + 11 * STEPS + 2 + 3 + 5 + 2)


def wire(*fields):
    return json.dumps(fields, separators=(",", ":")).encode() + b"\n"


def choose(score, draw):
    """Binary toy law on four equiprobable draws. Greedy ties choose zero."""
    return int(score >= 3 if draw is None else draw in range(score))


def check_stream(key, stream, rows):
    _, _, repeat, arm = key
    request = "/".join(map(str, (*key, stream)))
    clocks = {"engine": -1, "client": -1}
    ordinal = step = 0

    def take(kind, count=1, *payload, domain="client"):
        nonlocal ordinal
        ordinal += 1
        raw = next(rows)
        require(type(raw) is bytes and len(raw) <= 512, "frame size")
        try:
            event = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise Invalid("malformed frame") from exc
        require(type(event) is list and len(event) >= 12, "frame shape")
        ns = event[8]
        require(type(ns) is int and 0 <= ns < 2**63 and clocks[domain] <= ns, "clock")
        require(raw == wire(arm, repeat, request, stream, step, stream, 0, domain,
                            ns, kind, ordinal, count, *payload), kind)
        clocks[domain] = ns
        return ns

    state = 32 + 2 * repeat + stream
    arrival = take("arrival", 1, state, ("greedy", "sample")[stream])
    queue = take("queue")
    admit = take("admit")
    reused = (0, 16)[stream]
    take("prefix", 32, domain="engine")
    take("restore", reused, domain="engine")
    begin = take("prefill_begin", 32, domain="engine")
    finish = take("prefill_end", 32, reused, 32 - reused, domain="engine")
    require(finish > begin, "prefill span")
    start = take("active_begin")
    ticks = []
    executed = 0
    for step in range(1, STEPS + 1):
        drafts = 2 if step % 2 else 1
        executed += drafts
        take("offer", 2, domain="engine")
        take("draft", drafts, domain="engine")
        take("verify", drafts, domain="engine")
        take("accepted", domain="engine")
        take("bonus" if drafts == 1 else "correction", domain="engine")
        for pos in (2 * step - 1, 2 * step):
            score = state & 3
            draw = (pos + repeat) & 3 if stream else None
            token = choose(score, draw)
            take("commit", 1, pos, state, score, draw, token, domain="engine")
            state = (3 * state + token + 1) % 257
            if pos == 1:
                first = take("first_engine", domain="engine")
            if pos == 5:
                take("resumed_engine", domain="engine")
            take("callback", 1, pos, token, domain="engine")
            ticks.append(take("receipt", 1, pos, token))
            if pos == 1:
                take("reasoning")
            elif pos == 2:
                visible = take("first_visible")
            elif pos == 4:
                take("tool_request")
                take("guard_allow")
                take("execute")
                result = take("result_receipt")
                take("ingest")
            elif pos == 5:
                resumed = take("resumed_visible")
    end = take("active_end")
    done = take("complete", TOKENS, state, "stop", True)
    stats = delivery(ticks, start, end)
    require(stats["rate_ok"] and not stats["censored"] and stats["floor"] >= 400,
            "stream floor")
    require(resumed - result < SECOND // 2, "tool delay")
    rejected = executed - STEPS
    work = dict(offered=2*STEPS, eligible=2*STEPS, executed=executed, verified=executed,
                accepted=STEPS, rejected=rejected, discarded=0, unused=2*STEPS-executed,
                corrections=rejected, bonuses=STEPS-rejected, replay=0, commits=TOKENS,
                callbacks=TOKENS, delivered=len(ticks), survival=((STEPS, STEPS), (0, rejected)))
    return dict(stats, work=work, idle_ns=(start - arrival) + (done - end),
                queue_ns=admit - queue, prefill_ns=finish - begin,
                engine_from_prefill_ns=first-begin, delivery_ns=ticks[0]-arrival,
                visible_ns=visible-arrival, resume_ns=resumed-result,
                active_ns=end-start, elapsed_ns=done-arrival)


def trace(key, tape):
    require(type(tape) is tuple and len(tape) == ROWS, "trace length")
    rows = iter(tape)
    return tuple(check_stream(key, stream, rows) for stream in (0, 1))


def schedule(epoch):
    require(type(epoch) is int and 0 < epoch < 2**63, "external attempt")
    arms = ("base", "candidate")
    return [(epoch, phase, r, arm)
            for phase, n in (("warmup", 3), ("measure", 10))
            for r in range(n) for arm in (arms[::-1] if r % 2 else arms)]


def receipts(key, run):
    require(type(run) is tuple and len(run) == 22, "run length")
    tape = run[8]
    require(type(tape) is tuple and len(tape) == ROWS, "trace length")
    require(all(type(x) is bytes and 0 < len(x) <= 512
                for x in run[:8] + run[9:]), "receipt type")
    arm = key[-1]
    require(run[0] == wire("open", key, MANIFEST, EVENTS, "synthetic"), "open")
    for rank in range(3):
        require(run[1+rank] == wire("stage", key, rank, arm), "stage")
        require(run[4+rank] == wire("ready", key, rank, arm), "ready")
    require(run[7] == wire("start", key, "native", "armor", "isolated"), "start")
    require(all(type(x) is bytes and 0 < len(x) <= 512 for x in tape), "frame size")
    body = b"".join(tape)
    root = sha256(b"".join(run[:8]) + body).hexdigest()

    def bound(index, label, *fields):
        require(run[index] == wire(label, key, root, *fields), label)

    bound(9, "drain", True, 2, ROWS, len(body))
    for stream in (0, 1):
        bound(10+stream, "detail", stream, TOKENS, TOKENS, TOKENS)
    bound(12, "end", 2, 0, 0, 0, 0)
    bound(13, "completed", 2)
    bound(14, "rollback", "base")
    for rank in range(3):
        bound(15+rank, "restored", rank, "base")
        bound(18+rank, "readback", rank, "base")
    bound(21, "sealed")
    return run[21]


def compare(epoch, packet, previous_cut=None):
    """Caller pins the fresh epoch and previous interrupted prefix (raw SHA256)."""
    plan = schedule(epoch)
    require(type(packet) is tuple and len(packet) == len(plan) + 1 + (epoch > 1),
            "schedule")
    if epoch == 1:
        require(previous_cut is None, "unexpected recovery")
        anchor = b""
    else:
        require(type(previous_cut) is bytes and len(previous_cut) == 32, "prior cut")
        expected = tuple(wire(stage, epoch-1, previous_cut.hex(), epoch, rank, "base")
                         for stage in ("recover", "verify_base") for rank in range(3))
        proof = packet[0]
        require(type(proof) is tuple and len(proof) == 6 and
                all(type(row) is bytes for row in proof) and proof == expected, "recovery")
        anchor = b"".join(proof)
        packet = packet[1:]
    runs = tuple(zip(plan, packet[:-1], strict=True))
    seals = b"".join(receipts(key, run) for key, run in runs)
    require(type(packet[-1]) is bytes and packet[-1] ==
            wire("close", epoch, sha256(anchor + seals).hexdigest(), "synthetic_only"), "close")
    measured = []
    for key, run in runs:
        streams = trace(key, run[8])
        if key[1] == "measure":
            measured.append((key[2], key[3], streams))
    return dict(status="synthetic_only", authorized=False, measured=measured)
