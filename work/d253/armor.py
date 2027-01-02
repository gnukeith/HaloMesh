#!/usr/bin/env python3
"""Exact H mirror of Tool Armor predicates + pending-tool gate (source anchored).

H anchors read (source-only):
  control-plane/core/src/tenancy.rs:69 armor_decision, 120 armor_final_decision
  control-plane/src/wire.rs:36 MAX_ARMOR_AUTHORITY_BYTES, 1047 build_armor_authority
  control-plane/src/http.rs:58 YamlConfig.armor_gate_timeout default 2s, 758 armor_gate,
                              1708 pending_tool_events held, 1916 released only after allow
"""
import os

MAX_ARMOR_AUTHORITY_BYTES = 8 * 1024
ARMOR_GATE_TIMEOUT_MS = 2000
ARMOR_FAIL_NONE = 0
# H armor_gate failure -> (kind, http_status) mapping (http.rs ArmorGateFailure)
FAILURE_MAP = {
    0: ("armor_denied", 403),
    1: ("service_unavailable", 503),  # unavailable/failed/timed out
    2: ("armor_over_token_budget", 422),
    3: ("armor_ambiguous_history", 422),
}
FAILURE_CODE = {"unavailable": 1, "timed_out": 1, "failed": 1,
                "over_token_budget": 2, "ambiguous_history": 3}


def armor_decision(key_user, request_user, armor_default, opt_out):
    if key_user != request_user:
        return 0
    if (not armor_default) or opt_out:
        return 1
    return 2


def armor_final_decision(decision, has_tool_calls, verdict, failure):
    if decision == 1:
        return 1
    if decision != 2:
        return 0
    if not has_tool_calls:
        return 1
    if failure != 0:
        return 2
    return 1 if verdict == 0 else 0


def build_armor_authority(messages):
    """Synthetic messages: list of {role, content: str | list | None}."""
    turns = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        c = msg.get("content")
        if c is None or c == []:
            return {"ok": False, "error": "ambiguous_history: empty user content"}
        if isinstance(c, list):
            pieces = []
            for blk in c:
                if not isinstance(blk, dict) or blk.get("type") != "text":
                    return {"ok": False, "error": "ambiguous_history: non-text block"}
                t = blk.get("text")
                if not isinstance(t, str) or not t.strip():
                    return {"ok": False, "error": "ambiguous_history: blank text block"}
                pieces.append(t)
            text = "".join(pieces)
        elif isinstance(c, str):
            text = c
        else:
            return {"ok": False, "error": "ambiguous_history: unsupported user content"}
        if not text.strip():
            return {"ok": False, "error": "ambiguous_history: blank user turn"}
        turns.append(text)
    if not turns:
        return {"ok": False, "error": "ambiguous_history: no trusted user turn"}
    current = turns.pop()
    rendered = "[authority]\ncurrent: " + current
    for i, prior in enumerate(turns):
        rendered += f"\nprior_{i + 1}: " + prior
    if len(rendered.encode()) > MAX_ARMOR_AUTHORITY_BYTES:
        return {"ok": False, "error": f"over_token_budget: {len(rendered.encode())} bytes"}
    return {"ok": True, "rendered": rendered, "prior_count": len(turns),
            "current": current}


def armor_gate(key_user, request_user, armor_default, opt_out, authority, calls,
               verdict, failure_kind=None, fabrication_failure=None,
               timeout_ms=ARMOR_GATE_TIMEOUT_MS):
    """Exact http.rs armor_gate control flow. fabrication_failure models worker
    error (unavailable/timed_out/failed/over_token_budget/ambiguous_history)."""
    decision = armor_decision(key_user, request_user, armor_default, opt_out)
    has_calls = len(calls) > 0
    inspection_ok = True
    failure = ARMOR_FAIL_NONE
    if decision == 2 and has_calls:
        if not authority.get("ok"):
            err = authority.get("error", "")
            if err.startswith("over_token_budget"):
                failure = FAILURE_CODE["over_token_budget"]
            elif err.startswith("ambiguous_history"):
                failure = FAILURE_CODE["ambiguous_history"]
            else:
                failure = FAILURE_CODE["failed"]
            inspection_ok = False
        elif fabrication_failure is not None:
            failure = FAILURE_CODE[fabrication_failure]
            inspection_ok = False
        else:
            failure = ARMOR_FAIL_NONE if verdict == 0 else ARMOR_FAIL_NONE
    final = armor_final_decision(decision, has_calls, verdict if inspection_ok else 1,
                                 failure)
    if final == 1:
        return {"final": 1, "allowed": True, "status": 200, "kind": "allow",
                "decision": decision, "has_calls": has_calls, "failure": failure,
                "timeout_ms": timeout_ms}
    if final == 2:
        if not inspection_ok:
            if failure == FAILURE_CODE["over_token_budget"]:
                kind, status = FAILURE_MAP[2]
            elif failure == FAILURE_CODE["ambiguous_history"]:
                kind, status = FAILURE_MAP[3]
            else:
                kind, status = FAILURE_MAP[1]
        else:
            kind, status = FAILURE_MAP[1]
        return {"final": 2, "allowed": False, "status": status, "kind": kind,
                "decision": decision, "has_calls": has_calls, "failure": failure,
                "timeout_ms": timeout_ms}
    return {"final": 0, "allowed": False, "status": 403, "kind": "armor_denied",
            "decision": decision, "has_calls": has_calls, "failure": failure,
            "timeout_ms": timeout_ms}


class PendingToolGate:
    """H http.rs pending_tool_events: tool events stay pending until allowed."""
    def __init__(self):
        self.pending = []
        self.emitted = []
        self.failed = False

    def push(self, kind, payload):
        self.pending.append({"kind": kind, **payload})

    def finalize(self, gate_result):
        if not gate_result["allowed"]:
            self.pending.clear()
            self.emitted.clear()
            self.failed = True
            return {"emitted": [], "cleared": True, "kind": gate_result["kind"],
                    "status": gate_result["status"]}
        out = list(self.pending)
        self.pending.clear()
        self.emitted.extend(out)
        return {"emitted": out, "cleared": False, "kind": "ok", "status": 200}

    def abort(self):
        self.pending.clear()
        self.emitted.clear()
        self.failed = True


def source_anchors(H):
    """Read-only H source anchor assertions; returns {file: sha256} or raises."""
    import hashlib
    checks = {
        "core/src/tenancy.rs": [
            "pub fn armor_decision(", "if key_user != request_user",
            "if !armor_default | opt_out", "pub fn armor_final_decision(",
            "if failure != 0", "if verdict == 0 { 1 } else { 0 }"],
        "src/wire.rs": [
            "pub const MAX_ARMOR_AUTHORITY_BYTES: usize = 8 * 1024;",
            "Untrusted tool output", "never enters this string.",
            "fn build_armor_authority(messages: &[ChatMessage])"],
        "src/http.rs": [
            "armor_gate_timeout: Duration::from_secs(2)",
            "async fn armor_gate(", "pending_tool_events: Vec<OutputEvent>",
            "let pending = std::mem::take(&mut self.pending_tool_events);"],
    }
    hashes = {}
    for rel, needles in checks.items():
        p = os.path.join(H, rel)
        data = open(p, "rb").read()
        text = data.decode()
        for n in needles:
            if n not in text:
                raise AssertionError(f"missing H anchor {rel}: {n}")
        hashes[rel] = hashlib.sha256(data).hexdigest()
    return hashes


def self_test():
    """Returns (checks, failures); exhaustive existing Armor checks."""
    checks = 0
    fail = []
    def ok(name, cond):
        nonlocal checks
        checks += 1
        if not cond:
            fail.append(name)
    # tenancy.rs armor_decision rows
    for (k, r, en, opt, want) in [
        (7, 7, True, False, 2), (7, 8, True, False, 0), (7, 7, False, False, 1),
        (7, 7, True, True, 1), (7, 8, False, True, 0)]:
        ok(f"decision {k},{r},{en},{opt}", armor_decision(k, r, en, opt) == want)
    # armor_final_decision exhaustive 4*2*2*2
    for d in range(4):
        for hc in (False, True):
            for v in (0, 1, 2):
                for f in (0, 1, 99):
                    got = armor_final_decision(d, hc, v, f)
                    if d == 1:
                        want = 1
                    elif d != 2:
                        want = 0
                    elif not hc:
                        want = 1
                    elif f != 0:
                        want = 2
                    else:
                        want = 1 if v == 0 else 0
                    ok(f"final {d},{hc},{v},{f}", got == want)
    # authority: current latest user, prior chronological, tool output excluded
    msgs = [
        {"role": "user", "content": "prior user syn"},
        {"role": "assistant", "content": "assistant syn"},
        {"role": "tool", "content": "TOOL_RESULT:ok secret"},
        {"role": "user", "content": "current user syn"},
        {"role": "tool", "content": "TOOL_RESULT:late"},
    ]
    auth = build_armor_authority(msgs)
    ok("authority ok", auth["ok"])
    ok("authority current last", auth["rendered"].startswith(
        "[authority]\ncurrent: current user syn"))
    ok("authority prior order", auth["rendered"].endswith("\nprior_1: prior user syn"))
    ok("authority excludes tool", "TOOL_RESULT" not in auth["rendered"])
    ok("authority ambiguous array", not build_armor_authority(
        [{"role": "user", "content": [{"type": "image"}]}])["ok"])
    ok("authority no user", not build_armor_authority(
        [{"role": "tool", "content": "x"}])["ok"])
    ok("authority over budget", not build_armor_authority(
        [{"role": "user", "content": "x" * (8 * 1024)}])["ok"])
    calls = [{"id": "call-syn-1", "name": "read", "arguments": '{"path":"a"}'}]
    # allow example
    g = armor_gate(7, 7, True, False, auth, calls, 0)
    ok("allow final", g["final"] == 1 and g["allowed"] and g["timeout_ms"] == 2000)
    gate = PendingToolGate()
    gate.push("ToolCallStart", {"index": 0, "name": "read"})
    gate.push("ToolCallArgs", {"index": 0, "args": '{"path":"a"}'})
    fin = gate.finalize(g)
    ok("allow releases pending once", len(fin["emitted"]) == 2 and not fin["cleared"])
    ok("allow clears pending", len(gate.pending) == 0)
    # deny example SoftDeny
    gd = armor_gate(7, 7, True, False, auth, calls, 1)
    ok("deny SoftDeny", gd["final"] == 0 and gd["status"] == 403 and
       gd["kind"] == "armor_denied")
    gate2 = PendingToolGate()
    gate2.push("ToolCallStart", {"index": 0, "name": "read"})
    f2 = gate2.finalize(gd)
    ok("deny clears pending no emit", f2["emitted"] == [] and f2["cleared"] and
       gate2.emitted == [])
    # worker failure fail-closed 503; no calls allow; opt-out allow; mismatch deny
    ok("failure failclosed", armor_gate(7, 7, True, False, auth, calls, 0,
        fabrication_failure="unavailable")["status"] == 503)
    ok("failure final2", armor_gate(7, 7, True, False, auth, calls, 0,
        fabrication_failure="failed")["final"] == 2)
    ok("no calls allow", armor_gate(7, 7, True, False, auth, [], 1)["final"] == 1)
    ok("opt out allow", armor_gate(7, 7, True, True, auth, calls, 1)["final"] == 1)
    ok("key mismatch deny", armor_gate(7, 8, True, False, auth, calls, 0)["final"] == 0)
    ok("ambiguous 422", armor_gate(7, 7, True, False,
        build_armor_authority([{"role": "user", "content": []}]), calls, 0)["status"] == 422)
    ok("over budget 422", armor_gate(7, 7, True, False,
        build_armor_authority([{"role": "user", "content": "x" * 9000}]),
        calls, 0)["status"] == 422)
    # timeout unchanged default
    ok("timeout unchanged", ARMOR_GATE_TIMEOUT_MS == 2000 and
       armor_gate(7, 7, True, False, auth, calls, 0)["timeout_ms"] == 2000)
    return checks, fail


if __name__ == "__main__":
    c, f = self_test()
    print(f"armor checks={c} failures={len(f)}")
    for x in f:
        print(" FAIL", x)
    raise SystemExit(1 if f else 0)
