#!/usr/bin/env python3
"""Source-bound extraction for the mb4 group-gate harness.

Every arm compiles the real V functions (or the candidate's patched copies) with
only the engine type renamed at function boundaries. Nothing here executes
upstream code; it copies text and records checksums.
"""
from pathlib import Path
import hashlib
import os
import sys

arm, out = sys.argv[1], Path(sys.argv[2])
assert arm in ("base", "cand", "digest", "noterminal", "stale", "noorder", "ready")
V8 = Path(os.environ["V8"])
CAND = Path(os.environ["CAND"])
root = V8 if arm == "base" else CAND
src = root / "runtime/src"
out.mkdir(parents=True, exist_ok=True)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def func(path: Path, prefix: str) -> str:
    lines = path.read_text().splitlines(True)
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f"{prefix}: {len(hits)} matches in {path}")
    i = hits[0]
    depth, started = 0, False
    for j in range(i, len(lines)):
        depth += lines[j].count("{") - lines[j].count("}")
        started = started or "{" in lines[j]
        if started and depth == 0:
            return f'#line {i + 1} "{path.name}"\n' + "".join(lines[i:j + 1])
    raise SystemExit(f"unbalanced {prefix} in {path}")


def block(path: Path, first: str, count: int) -> str:
    lines = path.read_text().splitlines(True)
    i = next(k for k, l in enumerate(lines) if l.startswith(first))
    return f'#line {i + 1} "{path.name}"\n' + "".join(lines[i:i + count])


def bind(text: str) -> str:
    return text.replace("Engine &", "Fixture &").replace("DraftRunner &", "FixtureRunner &")


spec, engine, dsp = src / "spec.cpp", src / "engine.cpp", src / "dspine2.cpp"
order = [
    (spec, "static inline uint64_t mix64("),
    (spec, "bool spec_greedy("),
    (spec, "void spec_q_release("),
    (spec, "SpecVerifyMode spec_verify_mode("),
    (spec, "SpecVerifyPlan spec_verify_plan("),
    (spec, "void TokenHistory::grow("),
    (spec, "void TokenHistory::append("),
    (spec, "uint32_t ngram_draft("),
    (spec, "uint32_t ngram_draft_extended("),
    (spec, "void allocate_drafts("),
    (spec, "static void pack_drafts("),
    (spec, "hm_engine_status_t plan_drafts("),
    (dsp, "void dspine2_update_greedy_active("),
    (dsp, "double dspine2_stream_min_cum_prob("),
    (spec, "hm_engine_status_t run_drafts_budgeted("),
    (spec, "hm_engine_status_t propose_batch("),
    (spec, "hm_engine_status_t resolve_drafts("),
    (engine, "static hm_engine_status_t batch_draft_counts("),
]
logic = "".join(bind(func(p, pre)) for p, pre in order)
(out / "logic.inc").write_text(logic)
(out / "length.inc").write_text(block(dsp, "    const size_t n = size_t(rows) * k;", 2))
(out / "slotplan.inc").write_text(block(engine, "        plan.slots.push_back(meta);", 27))

gate = ""
if arm != "base":
    text = (src / "dspine2_group_gate.hpp").read_text()
    lines = [l for l in text.splitlines(True)
             if not l.startswith("#ifndef HM_DSPINE2") and not l.startswith("#define HM_DSPINE2")
             and not l.startswith("#endif") and not l.startswith('#include "runtime_internal.hpp"')
             and not l.startswith("#include <bit>") and not l.startswith("namespace hmrt {")
             and not l.startswith("} // namespace hmrt")]
    gate = bind("".join(lines))

    def swap(old, new, count=1):
        global gate
        if gate.count(old) != count:
            raise SystemExit(f"mutation anchor {old!r}: {gate.count(old)} matches")
        gate = gate.replace(old, new)

    if arm == "digest":
        swap("    bool same = true;",
             "    bool same = true;\n"
             "    uint32_t peer_words[kDspine2GateHeaderWords];")
        swap("        same &= std::memcmp(ex.peer[p], header, sizeof(header)) == 0;",
             "        std::memcpy(peer_words, ex.peer[p], sizeof(peer_words));\n"
             "        same &= dspine2_gate_digest(peer_words, kDspine2GateHeaderWords) =="
             " dspine2_gate_digest(header, kDspine2GateHeaderWords);")
        swap("        if (std::memcmp(all + size_t(r) * body_bytes, mine, body_bytes) != 0) {",
             "        uint32_t peer_body[kDspine2Slots * kDspine2GateSlotWords];\n"
             "        std::memcpy(peer_body, all + size_t(r) * body_bytes, body_bytes);\n"
             "        if (dspine2_gate_digest(peer_body, body_bytes / 4) !="
             " dspine2_gate_digest(local, body_bytes / 4)) {")
        swap("    const uint8_t *mine = all + size_t(e.cfg.rank) * body_bytes;",
             "    const uint8_t *mine = all + size_t(e.cfg.rank) * body_bytes;\n"
             "    (void)mine;")
        swap("/* Publish one record and take the unanimous decision.",
             "inline uint64_t dspine2_gate_digest(const uint32_t *w, size_t words) {\n"
             "    uint64_t d = 14695981039346656037ULL;\n"
             "    for (size_t i = 0; i < words; ++i) { d ^= uint64_t(w[i]); d *= 1099511628211ULL; }\n"
             "    return d;\n"
             "}\n\n"
             "/* Publish one record and take the unanimous decision.")
    elif arm == "noterminal":
        swap("    return dspine2_group_publish(e, gate, nullptr, 0, 0, false, 0, nullptr, false,\n"
             "                                 kDspine2GateKindTerminal, local_st);",
             "    (void)e;\n    gate.sealed = true;\n    gate.sealed_status = local_st;\n    return local_st;")
    elif arm == "stale":
        # The per-slot descriptor is built once per scope and reused for later
        # groups; the header (order, status, shape) stays live.
        swap("    dspine2_gate_body(local, slots, bs);",
             "    static thread_local bool have_body = false;\n"
             "    if (gate.ordinal <= 1) have_body = false;\n"
             "    if (!have_body) { dspine2_gate_body(local, slots, bs); have_body = true; }")
    elif arm == "noorder":
        swap("    if (kind != kDspine2GateKindGroup || status != HM_ENGINE_OK || !bs) return;",
             "    w[2] = w[3] = w[4] = w[5] = 0;\n"
             "    if (kind != kDspine2GateKindGroup || status != HM_ENGINE_OK || !bs) return;")
    elif arm == "ready":
        swap("        same &= std::memcmp(ex.peer[p], header, sizeof(header)) == 0;",
             "        same &= codes[p + 1] == header[1];")
        swap("        if (std::memcmp(all + size_t(r) * body_bytes, mine, body_bytes) != 0) {",
             "        if (std::memcmp(all + size_t(r) * body_bytes, mine, body_bytes) != 0 && false) {")
(out / "gate.inc").write_text(gate)

digests = []
for p in (src / "spec.cpp", src / "runtime_internal.hpp", src / "engine.cpp", src / "dspine2.cpp",
          src / "dspine2_group_gate.hpp"):
    if p.exists():
        digests.append(f"{sha(p)}  {p.relative_to(root)}")
(out / "sources.sha256").write_text("\n".join(digests) + "\n")
