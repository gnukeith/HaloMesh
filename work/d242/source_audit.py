#!/usr/bin/env python3
"""D242 static source audit: F19 pin vs offline isolation delta.

Usage: source_audit.py <pinned-f19-candidate> <delta-root> <isolation_delta.patch>
The delta root holds runtime/src files. Read-only; prints anchors and PASS/FAIL.
"""
import pathlib
import sys

fails = 0
checks = 0


def check(cond, msg):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print(f"FAIL {msg}")
    else:
        print(f"PASS {msg}")


def read(root, rel):
    p = pathlib.Path(root) / rel
    try:
        return p.read_text()
    except OSError as exc:
        check(False, f"read {p}: {exc}")
        return ""


def anchor(text, needle):
    pos = text.find(needle)
    if pos < 0:
        return 0
    return text.count("\n", 0, pos) + 1


def has_anchor(text, needle, label, root):
    line = anchor(text, needle)
    check(line > 0, f"{label} @ {root}:{line if line else 'MISSING'}")
    return line


def main():
    if len(sys.argv) != 4:
        print("usage: source_audit.py <pinned> <delta> <patch>", file=sys.stderr)
        return 2
    pinned, delta, patch_path = sys.argv[1:4]

    b_fwd = read(pinned, "runtime/src/forward.cpp")
    b_spec = read(pinned, "runtime/src/spec.cpp")
    b_tel = read(pinned, "runtime/src/spec_telemetry.hpp")
    b_eng = read(pinned, "runtime/src/engine.cpp")
    b_int = read(pinned, "runtime/src/runtime_internal.hpp")
    d_fwd = read(delta, "runtime/src/forward.cpp")
    d_spec = read(delta, "runtime/src/spec.cpp")
    d_tel = read(delta, "runtime/src/spec_telemetry.hpp")
    d_eng = read(delta, "runtime/src/engine.cpp")
    d_int = read(delta, "runtime/src/runtime_internal.hpp")
    d_dec = read(delta, "runtime/src/decision_capture.hpp")
    d_pfx = read(delta, "runtime/src/prefix.cpp")

    # Baseline F19 findings: per-token fields rendered under ordinary telemetry.
    has_anchor(b_fwd, "if (!spec_telem_on || row >= plan.rows.size()",
               "baseline note_decision gated only by telemetry.enabled()", "pinned")
    has_anchor(b_fwd, "build_decision(e, s, plan, plan.slots[slot_i], slot_i, row, tok, in_run)",
               "baseline builds per-token DecisionRecord", "pinned")
    has_anchor(b_fwd, "d.in_token = rp.token_id;", "baseline records raw input token id", "pinned")
    has_anchor(b_fwd, "d.out_token = token;", "baseline records raw output token id", "pinned")
    has_anchor(b_fwd, "d.seed = s.sp.seed;", "baseline records sampler seed", "pinned")
    has_anchor(b_fwd, "d.prefix_scope = s.prefix.scope;", "baseline records prefix scope", "pinned")
    has_anchor(b_fwd, "d.prior_lo = s.history.chain_lo;", "baseline records history chain", "pinned")
    has_anchor(b_fwd, "dec_cap::fold_pages(d.pages_lo, d.pages_hi, s.pages.data(), pages_used);",
               "baseline folds page history per emitted token", "pinned")
    has_anchor(b_fwd, "if (e.spec_telemetry.enabled()) {\n        e.dec_picks.assign",
               "baseline allocates dec_picks under ordinary telemetry", "pinned")
    has_anchor(b_fwd, "const bool cap = e.spec_telemetry.enabled();",
               "baseline HeadProjection captures picks under ordinary telemetry", "pinned")
    has_anchor(b_spec, "dec_cap::chain_step(chain_lo, chain_hi, token, pos);",
               "baseline updates history chain unconditionally", "pinned")
    has_anchor(b_tel, "~SpecState() { sink.stop(); }",
               "baseline destructor does not scrub dec/work_buf", "pinned")
    has_anchor(b_tel, "if (dec_n) {\n            out.puts(\",\\\"decisions\\\":[\");\n            char buf[640];",
               "baseline renders decisions with fixed 640-byte buffer", "pinned")
    has_anchor(b_tel, "void note_decision(const dec_cap::DecisionRecord &r) {\n        if (!scratch.active) return;",
               "baseline note_decision has no synthetic opt-in", "pinned")
    check("scrub_sensitive" not in b_tel, "baseline has no scrub_sensitive")
    check("dec_picks" not in b_eng, "baseline scrub_host_staging omits dec_picks")
    has_anchor(b_int, "void append(uint32_t token, bool index = true);",
               "baseline append has no capture_chain flag", "pinned")

    # Delta: explicit per-instance fail-closed opt-in, no environment switch.
    has_anchor(d_tel, "bool synthetic_decisions = false;",
               "delta synthetic opt-in defaults false", "delta")
    has_anchor(d_tel, "bool enable_synthetic_decisions(bool enabled = true) {",
               "delta explicit per-instance synthetic API", "delta")
    has_anchor(d_tel, "if (!synthetic_decisions || !scratch.active) return;",
               "delta note_decision rejects non-synthetic", "delta")
    has_anchor(d_tel, "if (state_ && state_->synthetic_decisions) state_->note_decision(r);",
               "delta facade drops non-synthetic decisions", "delta")
    has_anchor(d_tel, "if (synthetic_decisions && dec_n) {",
               "delta renders decisions only when synthetic enabled", "delta")
    has_anchor(d_tel, "void scrub_sensitive() {", "delta defines scrub_sensitive", "delta")
    has_anchor(d_tel, "state_->scrub_sensitive();", "delta stop_output scrubs", "delta")
    has_anchor(d_tel, "char buf[dec_cap::kMaxDecisionJsonBytes];",
               "delta record buffer sized to max JSON bound", "delta")
    check("char buf[640]" not in d_tel, "delta removes fixed 640-byte buffer")
    has_anchor(d_dec, "inline constexpr size_t kMaxDecisionJsonBytes = 1088u;",
               "delta max record JSON bound constant", "delta")
    has_anchor(d_dec, "if (!out) return need;", "delta render_json size query", "delta")
    has_anchor(d_dec, "if (!need || need >= cap) return 0u;",
               "delta render_json fail-closed on truncation", "delta")
    check("if (!cap) return 0;" not in d_dec, "delta removes silent cap truncation")
    has_anchor(d_fwd, "if (!dec_capture_on || row >= plan.rows.size()",
               "delta note_decision requires explicit synthetic flag", "delta")
    has_anchor(d_fwd, "if (dec_capture_on) {\n        e.dec_picks.assign",
               "delta dec_picks allocated only for synthetic capture", "delta")
    has_anchor(d_fwd, "engine.spec_telemetry.synthetic_decisions_enabled()",
               "delta TokenSink history chain gated", "delta")
    has_anchor(d_spec, "if (capture_chain) dec_cap::chain_step(chain_lo, chain_hi, token, pos);",
               "delta history chain only when synthetic capture enabled", "delta")
    check("dec_cap::chain_step(chain_lo, chain_hi, token, pos);" not in
          d_spec.replace("if (capture_chain) dec_cap::chain_step(chain_lo, chain_hi, token, pos);", ""),
          "delta removes unconditional history chain update")
    has_anchor(d_int, "void append(uint32_t token, bool index = true, bool capture_chain = false);",
               "delta append defaults capture_chain false", "delta")
    has_anchor(d_pfx, "e.spec_telemetry.synthetic_decisions_enabled()",
               "delta prefix restore chain gated", "delta")
    has_anchor(d_eng, "scrub_host_vec(e.dec_picks, false);",
               "delta scrubs dec_picks at teardown", "delta")
    has_anchor(d_eng, "e.spec_telemetry.scrub_sensitive();",
               "delta engine teardown scrubs diagnostics", "delta")

    patch = pathlib.Path(patch_path).read_text()
    added = [ln for ln in patch.splitlines()
             if ln.startswith("+") and not ln.startswith("+++")]
    check(all("getenv" not in ln for ln in added), "delta adds no getenv switch")
    check(all("HALOMESH_" not in ln for ln in added), "delta adds no HALOMESH_ env knob")
    check(all("#pragma" not in ln for ln in added), "delta adds no compiler suppression")
    check(all("TODO" not in ln for ln in added), "delta adds no TODO")

    print(f"checks={checks} failures={fails}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
