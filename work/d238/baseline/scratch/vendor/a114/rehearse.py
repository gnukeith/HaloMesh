"""Synthetic L2 fixture producer and negative controls. No operational inputs."""
from hashlib import sha256
from itertools import combinations_with_replacement
import json

import adjudicate as gate


def windows():
    checked = 0
    for end in range(3, 9):
        for n in range(6):
            for ticks in combinations_with_replacement(range(end), n):
                want = min(sum(t <= x < t + 3 for x in ticks) for t in range(end - 2))
                got = gate.delivery(ticks, 0, end, 3)
                if got["floor"] != want:
                    raise AssertionError((ticks, end, got, want))
                checked += 1
    short = gate.delivery([2], 0, 9)
    if short["floor"] is not None or not short["censored"] or short["stall_ns"] != 7:
        raise AssertionError(short)
    edge = gate.delivery([0] * 399 + [1, 10], 0, 11, 10)
    if edge["floor"] != 2 or edge["p99_ns"] != 0 or edge["stall_ns"] != 9:
        raise AssertionError(edge)
    print("exact_windows", checked)


def line(*fields):
    return (json.dumps(fields, separators=(",", ":")) + "\n").encode()


def make_events(key):
    epoch, phase, repeat, arm = key
    for stream in (0, 1):
        ordinal = 0
        step = 0
        request = f"{epoch}/{phase}/{repeat}/{arm}/{stream}"
        prior = 32 + repeat * 2 + stream

        def emit(kind, time, count=1, *extra, clock="client"):
            nonlocal ordinal
            ordinal += 1
            return line(arm, repeat, request, stream, step, stream, 0, clock,
                        time, kind, ordinal, count, *extra)

        yield emit("arrival", 0, 1, prior, "sample" if stream else "greedy")
        yield emit("queue", 1)
        yield emit("admit", 2)
        yield emit("prefix", 100, 32, clock="engine")
        yield emit("restore", 150, 16 * stream, clock="engine")
        yield emit("prefill_begin", 200, 32, clock="engine")
        yield emit("prefill_end", 300, 32, 16 * stream, 32 - 16 * stream, clock="engine")
        yield emit("active_begin", 1_000)
        delta = 48_000_000 + repeat * 10_000 - (arm == "candidate") * 400_000
        for step in range(1, 221):
            t = 1000 + (step - 1) * delta
            miss = step % 2
            for i, (kind, count) in enumerate((
                ("offer", 2), ("draft", 1 + miss), ("verify", 1 + miss),
                ("accepted", 1), ("correction" if miss else "bonus", 1)
            )):
                yield emit(kind, t + i, count, clock="engine")
            for index in range(2):
                pos = 2 * step - 1 + index
                score = prior % 4
                draw = (repeat + pos) % 4 if stream else None
                token = int(draw < score) if stream else int(score > 2)
                at = t + index * (delta // 2)
                yield emit("commit", at+5, 1, pos, prior, score, draw, token, clock="engine")
                prior = (prior * 3 + 1 + token) % 257
                if pos in (1, 5):
                    yield emit("first_engine" if pos == 1 else "resumed_engine",
                               at+6, clock="engine")
                yield emit("callback", at+7, 1, pos, token, clock="engine")
                yield emit("receipt", at+8, 1, pos, token)
                if pos == 1:
                    yield emit("reasoning", at+9)
                if pos == 2:
                    yield emit("first_visible", at+9)
                if pos == 4:
                    for delay, kind in enumerate(("tool_request", "guard_allow", "execute",
                                                  "result_receipt", "ingest"), 9):
                        yield emit(kind, at+delay)
                if pos == 5:
                    yield emit("resumed_visible", at+9)
        yield emit("active_end", 1000 + 220 * delta)
        yield emit("complete", 1010 + 220 * delta, 440, prior, "stop", True)


def trace_test():
    tape = tuple(make_events((1, "measure", 0, "base")))
    metrics = gate.trace((1, "measure", 0, "base"), tape)
    if len(metrics) != 2 or any(m["floor"] != 416 for m in metrics):
        raise AssertionError(metrics)
    for m in metrics:
        if m.get("work") != dict(offered=440, eligible=440, executed=330, verified=330,
                                 accepted=220, rejected=110, discarded=0, unused=110,
                                 corrections=110, bonuses=110, replay=0, commits=440,
                                 callbacks=440, delivered=440, survival=((220,220),(0,110))):
            raise AssertionError("work accounting")
    for score in range(4):
        if sum(gate.choose(score, d) for d in range(4)) != score:
            raise AssertionError("toy sampled law")
    print("binary_law_cases", 16)
    print("events_per_run", len(tape), "base_r0", metrics[0])


def make_run(key, tape=None):
    if tape is None:
        tape = tuple(make_events(key))
    arm = key[-1]
    frames = [line("open", key, gate.MANIFEST, gate.EVENTS, "synthetic")]
    for stage in ("stage", "ready"):
        frames.extend(line(stage, key, rank, arm) for rank in range(3))
    frames.append(line("start", key, "native", "armor", "isolated"))
    body = b"".join(tape)
    root = sha256(b"".join(frames) + body).hexdigest()
    frames.append(tape)
    frames.append(line("drain", key, root, True, 2, len(tape), len(body)))
    for stream in (0, 1):
        frames.append(line("detail", key, root, stream, 440, 440, 440))
    frames.append(line("end", key, root, 2, 0, 0, 0, 0))
    frames.append(line("completed", key, root, 2))
    frames.append(line("rollback", key, root, "base"))
    for stage in ("restored", "readback"):
        frames.extend(line(stage, key, root, rank, "base") for rank in range(3))
    frames.append(line("sealed", key, root))
    return tuple(frames)


def bundle(runs, epoch=1, proof=()):
    roots = b"".join(proof) + b"".join(run[-1] for run in runs)
    start = (proof,) if proof else ()
    return (*start, *runs, line("close", epoch, sha256(roots).hexdigest(), "synthetic_only"))


def campaign(epoch):
    runs = []
    for phase, count in (("warmup", 3), ("measure", 10)):
        for repeat in range(count):
            arms = ["base", "candidate"]
            if repeat % 2:
                arms.reverse()
            for arm in arms:
                runs.append(make_run((epoch, phase, repeat, arm)))
    return bundle(runs, epoch)


def reject(call, *args):
    try:
        call(*args)
    except gate.Invalid:
        return
    raise AssertionError(f"{call.__name__} accepted invalid evidence")


def replace(items, i, value):
    return items[:i] + (value,) + items[i+1:]


def boundaries(packet):
    cuts = drops = arms = 0
    for i in range(len(packet)):
        reject(gate.compare, 1, packet[:i])
    for i, run in enumerate(packet[:-1]):
        key = tuple(json.loads(run[0])[1])
        reject(gate.compare, 1, packet[:i] + packet[i+1:])
        reject(gate.compare, 1, replace(packet, i, packet[i ^ 1]))
        arms += 1
        for j in range(len(run)):
            reject(gate.receipts, key, run[:j])
            reject(gate.receipts, key, run[:j] + run[j+1:])
            cuts += 1
        tape = run[8]
        for j, frame in enumerate(tape):
            reject(gate.trace, key, tape[:j])
            cuts += 1
            if b'"commit"' in frame:
                reject(gate.trace, key, tape[:j] + tape[j+1:])
                drops += 1
    if (cuts, drops, arms) != (127452, 22880, 26):
        raise AssertionError((cuts, drops, arms))
    print("packet_prefixes", len(packet), "run_and_event_prefixes", cuts,
          "dropped_commits", drops, "missing_or_substituted_arms", arms, "each")


def rollback(packet):
    key = (1, "warmup", 0, "base")
    run = packet[0]
    old = make_run((2, *key[1:]))
    for index in range(len(run)):
        reject(gate.compare, 1, replace(packet, 0, replace(run, index, old[index])))
    for mask in range(63):
        broken = tuple(old[i] if 15 <= i <= 20 and not mask & (1 << (i-15))
                       else item for i, item in enumerate(run))
        reject(gate.compare, 1, replace(packet, 0, broken))
    for index in (9, 10, 11, 12, 13, 14, 15, 18, 21):
        reject(gate.compare, 1, replace(packet, 0, replace(run, index, run[index][:-1])))
    reject(gate.compare, 1, (*packet, packet[-1]))
    reject(gate.compare, 1, (*packet[:-1], old[-1]))
    reject(gate.compare, 2, packet)
    print("stale_slots", len(run), "incomplete_restore_masks", 63,
          "torn_terminal_receipts", 9)


def resume(packet):
    retry = campaign(2)
    reject(gate.compare, 2, retry)
    first = packet[0]
    cut = sha256(b"".join(first[:8] + first[8][:13])).digest()
    proof = tuple(line(stage, 1, cut.hex(), 2, rank, "base")
                  for stage in ["recover", "verify_base"] for rank in [0, 1, 2])
    runs = retry[:-1]
    recovered = bundle(runs, 2, proof)
    reject(gate.compare, 2, recovered)
    reject(gate.compare, 2, recovered, bytes(32))
    reject(gate.compare, 2, bundle(packet[:-1], 2, proof), cut)
    reject(gate.compare, 2, (proof, *retry), cut)
    for i in range(len(proof)):
        reject(gate.compare, 2, bundle(runs, 2, proof[:i]), cut)
    for mask in range(63):
        partial = tuple(row if mask & (1 << i) else row.replace(b'"base"', b'"unknown"')
                        for i, row in enumerate(proof))
        reject(gate.compare, 2, bundle(runs, 2, partial), cut)
    verify_result(gate.compare(2, recovered, cut))
    print("recovery_prefixes", len(proof), "incomplete_recovery_masks", 63,
          "fresh_complete_retry", "synthetic_only")


def verify_result(result):
    measured = result["measured"]
    if result["status"] != "synthetic_only" or result["authorized"] is not False:
        raise AssertionError("authorization")
    expected = {(r, arm) for r in range(10) for arm in ("base", "candidate")}
    if len(measured) != 20 or {(r, a) for r, a, _ in measured} != expected:
        raise AssertionError("pairs")
    for r, arm, streams in measured:
        expected_ns = 10_560_001_010 + 2_200_000 * r - 88_000_000 * (arm == "candidate")
        if len(streams) != 2 or any(s["elapsed_ns"] != expected_ns for s in streams):
            raise AssertionError("full elapsed")


def corrupt(packet):
    key = (1, "warmup", 0, "base")
    run = packet[0]
    tape = run[8]
    first = {}
    for i, raw in enumerate(tape):
        row = json.loads(raw)
        first.setdefault((row[3], row[9]), i)
    mutations = 0

    def reseal(rows):
        nonlocal mutations
        changed = make_run(key, rows)
        gate.receipts(key, changed)
        reject(gate.compare, 1, bundle((changed, *packet[1:-1])))
        mutations += 1

    def edit(kind, column, value, stream=0):
        i = first[stream, kind]
        row = json.loads(tape[i])
        row[column] = value
        reseal(replace(tape, i, line(*row)))

    for stream, kind in first:
        edit(kind, 9, "cancel", stream)
    for col, value in enumerate(("candidate", False, "stale", 1, 2, 1, 1, "client",
                                  -1, "draft", 0, True, 2, 31, 4, 0, 1)):
        edit("commit", col, value)
    edit("commit", 15, 3, 1)
    edit("commit", 16, 1, 1)
    edit("prefill_end", 13, 31)
    edit("complete", -1, 1)
    edit("complete", -2, "length")
    edit("active_begin", 8, 2**63)
    edit("arrival", 8, -1)
    edit("queue", 8, False)
    edit("admit", 8, 0)
    edit("receipt", 8, 2**62)
    index = first[0, "commit"]
    for bad in (b"{}", b"[", b"\xff", tape[index][:-1], tape[index+1]):
        reseal(replace(tape, index, bad))
    reject(gate.trace, key, replace(tape, index, b"x"*513))
    reject(gate.trace, key, replace(tape, index, None))
    reject(gate.compare, 1, replace(packet, 0, replace(run, 8, tape[::-1])))
    # A monotone, full-count client burst can hide a ten-second final silence.
    burst = []
    for raw in tape:
        row = json.loads(raw)
        if row[3] == 1 and row[7] == "client" and row[9] not in ("active_end", "complete"):
            row[8] //= 100
        burst.append(line(*row))
    reseal(tuple(burst))
    # A balanced loss ledger still loses a detail. Keep the success and seal fields.
    for i, col, value in [(0, 2, "wrong"), (0, 3, "wrong"), (7, 3, "off"),
                          (9, 3, False), (10, -1, 439), (12, -1, 1), (13, -1, 1),
                          (15, 3, True), (18, -1, "candidate")]:
        row = json.loads(run[i])
        row[col] = value
        reject(gate.compare, 1, replace(packet, 0, replace(run, i, line(*row))))
    end = json.loads(run[12])
    end[3:5] = [1, 1]
    fault = replace(run, 12, line(*end))
    fault = replace(fault, 11, run[10])
    if json.loads(fault[9])[3] is not True or json.loads(fault[13])[3] != 2:
        raise AssertionError("control lacks misleading success")
    reject(gate.compare, 1, replace(packet, 0, fault))
    last = packet[-2][8]
    failure = json.loads(last[-1])
    failure[-1] = False
    late = make_run((1, "measure", 9, "base"), (*last[:-1], line(*failure)))
    reject(gate.compare, 1, bundle((*packet[:-2], late)))
    mutations += 1
    if mutations != 92:
        raise AssertionError(mutations)
    print("resealed_invalid_traces", mutations, "balanced_loss_false_success", "rejected")


if __name__ == "__main__":
    windows()
    trace_test()
    packet = campaign(1)
    reject(gate.compare, 1, packet[:-1])
    result = gate.compare(1, packet)
    verify_result(result)
    print(result["status"], "authorized", result["authorized"], "measured", len(result["measured"]))
    for arm in ("base", "candidate"):
        values = sorted(streams[0]["elapsed_ns"] for _, a, streams in result["measured"] if a == arm)
        print(arm, "fixture_elapsed_ns_min_median_max", values[0], (values[4]+values[5])//2, values[-1])
    boundaries(packet)
    rollback(packet)
    resume(packet)
    corrupt(packet)
