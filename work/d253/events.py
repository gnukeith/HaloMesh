#!/usr/bin/env python3
"""Synthetic caller/parser/guard/tool event tape for D253.

Synthetic IDs only (request-allow/deny, tokens 1000+, slots/steps from real
MF8 host.json). Link fields follow compare-v1/mf1 INTERFACE.md; per-kind count is
contiguous 1..N, request ordinal contiguous 0..N-1, one caller monotonic domain.
"""
import json

LINK = ("arm", "repeat", "request", "stream", "step", "slot", "rank", "domain",
        "time_ns", "kind", "ordinal", "count")


class Tape:
    def __init__(self, arm="d253", repeat=0):
        self.arm, self.repeat = arm, repeat
        self.at = 1_000_000_000
        self.events = []
        self.ord = {}
        self.count = {}

    def emit(self, request, kind, step, slot=None, stream=0, **payload):
        self.at += 100_000
        req = request
        o = self.ord.get(req, 0)
        self.ord[req] = o + 1
        key = (req, kind)
        c = self.count.get(key, 0) + 1
        self.count[key] = c
        ev = {"arm": self.arm, "repeat": self.repeat, "request": req,
              "stream": stream, "step": step, "slot": slot, "rank": 0,
              "domain": "caller", "time_ns": self.at, "kind": kind,
              "ordinal": o, "count": c}
        ev.update(payload)
        self.events.append(ev)
        return ev


def build(host, req_allow="req-syn-allow", req_deny="req-syn-deny",
          tool_verdict_allow=0, tool_verdict_deny=1):
    steps = host["steps"]
    assert len(steps) >= 2, "need 2+ steps"
    t = Tape()
    last_step = steps[-1]["step_index"]
    for si, st in enumerate(steps, 1):
        step = st["step_index"]
        calls, ack, refused = st["calls"], st["ack"], st["refused"]
        hist = st["history_len"]
        if refused or ack < hist:
            raise ValueError(f"unexpected host shape step {step}: {st}")
        au = ack - hist
        if step == last_step:
            t.emit(req_allow, "resumed_engine_generation", step,
                   token_id=1000 + step * 100, abs_pos=0)
        committed = hist
        for i in range(calls):
            token = 1000 + step * 100 + i
            accepted = i < ack
            t.emit(req_allow, "engine_callback", step, slot=0, stream=0,
                   outcome="accepted" if accepted else "unknown",
                   token_id=token, abs_pos=i,
                   flags=(1 if i == 0 else 0) | (8 if st.get("prefill_history") and i >= ack - st["prefill_history"] else 0))
            if i == 0 and step == 1:
                t.emit(req_allow, "first_reasoning", step, slot=None,
                       chunk="syn-reason")
            if i == 4 and step == 1:
                t.emit(req_allow, "first_visible_response", step, slot=None,
                       chunk="syn-visible")
            if accepted and committed > 0 and not (au and i == ack - 1):
                t.emit(req_allow, "target_commit", step, slot=0,
                       token_id=token, abs_pos=i, prior_digest=("0" * 64)[:16])
                committed -= 1
            if accepted and au and i == ack - 1:
                t.emit(req_allow, "append_failure", step, slot=0,
                       token_id=token, abs_pos=i)
        assert committed == 0, (step, hist)
        if st.get("planned_cancel"):
            for _ in range(st["planned_cancel"]):
                t.emit(req_allow, "stream_cancelled", step, slot=2,
                       planned_known=False)
        if step == 1:
            t.emit(req_allow, "tool_request", step, slot=None,
                   call_id="call-syn-1", name="read", args='{"path":"a"}',
                   pending=True)
            # Armor gate allow (verified by armor.armor_gate in integrate)
            t.emit(req_allow, "guard_decision", step, slot=None,
                   decision=1, allowed=True, has_calls=True,
                   armor_decision=2, verdict=tool_verdict_allow, failure=0,
                   timeout_ms=2000, gate_kind="allow", status=200)
            t.emit(req_allow, "guarded_tool_receipt", step, slot=None,
                   call_id="call-syn-1", call_count=1)
            t.emit(req_allow, "tool_execution", step, slot=None,
                   call_id="call-syn-1", executions=1)
            t.emit(req_allow, "tool_result_receipt", step, slot=None,
                   call_id="call-syn-1", marker="TOOL_RESULT:ok")
            t.emit(req_allow, "ingestion", step, slot=None,
                   input_count=96, tool_result_excluded_from_armor=True)
        if step == last_step:
            t.emit(req_allow, "resumed_visible_answer", step, slot=None,
                   chunk="syn-resumed-visible")
            t.emit(req_allow, "completion", step, slot=None,
                   finish_reason="stop", task_success=True)
    # Denial example (separate synthetic request; SoftDeny tool call)
    t.emit(req_deny, "engine_callback", 1, slot=0, stream=0,
           outcome="accepted", token_id=9001, abs_pos=0, flags=1)
    t.emit(req_deny, "target_commit", 1, slot=0, token_id=9001, abs_pos=0,
           prior_digest=("0" * 16))
    t.emit(req_deny, "first_reasoning", 1, slot=None, chunk="deny-reason")
    t.emit(req_deny, "first_visible_response", 1, slot=None,
           chunk="syn-deny-visible")
    t.emit(req_deny, "tool_request", 1, slot=None, call_id="call-syn-2",
           name="read", args='{"path":"b"}', pending=True)
    t.emit(req_deny, "guard_decision", 1, slot=None, decision=0,
           allowed=False, has_calls=True, armor_decision=2,
           verdict=tool_verdict_deny, failure=0, timeout_ms=2000,
           gate_kind="armor_denied", status=403)
    t.emit(req_deny, "failure", 1, slot=None, gate_kind="armor_denied", status=403)
    return t.events


def write(events, path):
    with open(path, "w") as fh:
        for ev in events:
            fh.write(json.dumps(ev, separators=(",", ":")) + "\n")


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


if __name__ == "__main__":
    import sys
    host = json.load(open(sys.argv[1]))
    ev = build(host)
    write(ev, sys.argv[2])
    print(f"events={len(ev)} allow={sum(e['request'].endswith('allow') for e in ev)} "
          f"deny={sum(e['request'].endswith('deny') for e in ev)}")
