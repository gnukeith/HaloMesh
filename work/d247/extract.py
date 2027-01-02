#!/usr/bin/env python3
"""Extract verified production planner C++ slices from pinned y20 sources."""
import argparse
import hashlib
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--y20", required=True)
ap.add_argument("--v", required=True)
ap.add_argument("--w", required=True)
ap.add_argument("--h", required=True)
ap.add_argument("--g", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

y20_root = Path(a.y20)
y20 = y20_root / "candidate"
v = Path(a.v)
w = Path(a.w)
h = Path(a.h)
g = Path(a.g)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require_sha(path, want):
    got = sha(path)
    if got != want:
        raise SystemExit(f"sha mismatch {path}: got {got} want {want}")

def require_text(path, needle):
    text = path.read_text()
    if needle not in text:
        raise SystemExit(f"missing verified source text in {path}: {needle!r}")
    return text

def line_no(path, needle):
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines, 1):
        if needle in line:
            return i
    raise SystemExit(f"source line not found in {path}: {needle!r}")

# Full-file pins checked before extraction.
require_sha(y20 / "runtime/src/spec.cpp",
            "3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c")
require_sha(y20 / "runtime/src/runtime_internal.hpp",
            "aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c")
require_sha(y20 / "runtime/src/engine.cpp",
            "eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8")
require_sha(y20 / "runtime/src/forward.cpp",
            "49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718")
require_sha(y20 / "runtime/src/dspine2.cpp",
            "32d1685fa78009bb1aa58cce11a5be99acf3ba224972db52615ec23366c75c10")
require_sha(y20_root / "base/runtime/src/dspine2.cpp",
            "6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab")
require_sha(v / "runtime/src/dspine2.cpp",
            "6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab")
require_sha(w / "runtime/src/dspine2.cpp",
            "6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab")
require_sha(v / "runtime/src/spec.cpp",
            "3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c")
require_sha(w / "runtime/src/spec.cpp",
            "3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c")

# Planner files are identical in y20 base/candidate except dspine2; verify that.
for rel, want in {
    "runtime/src/spec.cpp": "3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c",
    "runtime/src/runtime_internal.hpp": "aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c",
    "runtime/src/engine.cpp": "eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8",
    "runtime/src/forward.cpp": "49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718",
}.items():
    require_sha(y20_root / "base" / rel, want)
    require_sha(y20 / rel, want)

# H/G control-plane pins and default/validation facts.
h_main = h / "src/main.rs"
g_main = g / "src/main.rs"
h_ffi = h / "src/ffi.rs"
g_ffi = g / "src/ffi.rs"
wire = h / "src/wire.rs"
g_wire = g / "src/wire.rs"
require_sha(h_main, "7c8e6f9fcdda7b7255e023883178dca40a63ece6180968f4ac0d0924054d3c89")
require_sha(g_main, "5c4298d4dee12e54bb0aace4f713e15d884e3ffd52a161cad3aa8e8e64e326f3")
require_sha(h_ffi, "f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334")
require_sha(g_ffi, "f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b")
require_sha(wire, "6f5e14bd85e1d1b4ade843b7b69cb062f13dca45a99cd350d54400ec758d37f9")
require_sha(g_wire, "6f5e14bd85e1d1b4ade843b7b69cb062f13dca45a99cd350d54400ec758d37f9")

spec_default = 'let spec_enabled = parse_bool_env("HALOMESH_SPEC_ENABLED")?.unwrap_or(false);'
for p in (h_main, g_main):
    require_text(p, spec_default)
require_text(g_main, 'let adaptive_mixed_all = parse_bool_env("HALOMESH_ADAPTIVE_MIXED_ALL")?.unwrap_or(false);')
require_text(h_ffi, "flags: u32::from(self.spec_enabled),")
require_text(g_ffi, "flags: u32::from(self.spec_enabled),")
require_text(h_ffi, "let Some(seed) = self.ext.seed_drafts else {")
require_text(g_ffi, "let Some(seed) = self.ext.seed_drafts else {")
require_text(h_ffi, "if seq.prefill_done && seq.terminal.is_none() {")
require_text(g_ffi, "if seq.prefill_done && seq.terminal.is_none() {")
require_text(wire, "let temperature = request.temperature.unwrap_or(1.0);")
require_text(wire, "if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {")
require_text(wire, "let top_p = request.top_p.unwrap_or(1.0);")
require_text(wire, "if !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {")
require_text(wire, "let top_k = request.top_k.unwrap_or(0);")
require_text(wire, "if top_k > 129_280 {")

# C++ runtime env parsing and graph gate lines.
eng = y20 / "runtime/src/engine.cpp"
require_text(y20 / "runtime/src/runtime_internal.hpp",
             "uint32_t suffix_limit = 128, suffix_min = 4;")
require_text(y20 / "runtime/src/runtime_internal.hpp",
             "uint32_t spec_max_active = 3, spec_multi_k = 2;")
require_text(y20 / "runtime/src/runtime_internal.hpp",
             "bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;")
for line in (
    '!number("HALOMESH_HIP_GRAPHS", graphs, 0, 1) ||',
    '!number("HALOMESH_CP_GRAPH", cp, 0, 1) ||',
    '!number("HALOMESH_RDMA_ZEROCOPY", zero, 0, 1) ||',
    '!number("HALOMESH_BATCH_SPEC_ADAPTIVE", adaptive, 0, 1) ||',
    '!number("HALOMESH_DSPINE2_K", e.dspine2_k, 1, kDspine2Block) ||',
    '!number("HALOMESH_SPEC_MAX_ACTIVE", e.spec_max_active, 1, kSpecSlots) ||',
    '!number("HALOMESH_SPEC_MULTI_K", e.spec_multi_k, 0, kMaxDraftBlock) ||',
    '!number("HALOMESH_SUFFIX_MAX_K", e.suffix_limit, 0, kSpecMaxDrafts) ||',
    '!parse_mr_ffn_mode(std::getenv("HALOMESH_MULTIRUN_FFN_GRAPHS"), mr_ffn) ||',
    'if (!e.hip_graphs || !e.rdma_zero_copy || rc.slots < 2 || !replicated_decode(e.w))',
):
    require_text(eng, line)

# W planner identity: same C++ planner lines even though non-planner Engram fields differ.
for line in (
    "uint32_t suffix_limit = 128, suffix_min = 4;",
    "uint32_t spec_max_active = 3, spec_multi_k = 2;",
    "if (!adaptive || active <= 1) return kSpecMaxDrafts;",
    "if (active > max_active) return 0u;",
    "unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);",
    "return active <= max_active ? kSpecMaxDrafts : 16u;",
    "bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }",
):
    if line not in (w / "runtime/src/runtime_internal.hpp").read_text() and \
       line not in (w / "runtime/src/spec.cpp").read_text():
        raise SystemExit(f"W planner line missing: {line!r}")
require_text(w / "runtime/src/engine.cpp", "static hm_engine_status_t batch_draft_counts(")
require_text(w / "runtime/src/engine.cpp", "unsigned active = std::count_if(batch.slots,batch.slots+batch.n_slots,")
require_text(w / "runtime/src/forward.cpp", "auto status = propose_batch(e, {requests,pending}, next_active, plan.step_id);")
require_text(w / "runtime/src/forward.cpp", "auto st = resolve_drafts(e, plan);")

# Fast path source pins / predicates.
dsp = y20 / "runtime/src/dspine2.cpp"
require_text(dsp, "static uint32_t dspine2_merge_topk_unordered_fast(")
require_text(dsp, "if (ordered || k_out <= 64u || start == rows) return start;")
require_text(dsp, "if (k_per_rank > cap || k_out > cap || k_out >= n_valid) return start;")
require_text(dsp, "const uint32_t k_cand = kDspine2Pass1TopK;")
require_text(dsp, "dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,")
require_text(dsp, "e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true);")
base_dsp = (y20_root / "base/runtime/src/dspine2.cpp").read_text()
if "dspine2_merge_topk_unordered_fast" in base_dsp:
    raise SystemExit("clean stock unexpectedly contains y20 fast function")

def lines(path, start, end, first_needle, last_needle):
    ls = path.read_text().splitlines()
    if not (1 <= start <= end <= len(ls)):
        raise SystemExit(f"bad range {path}:{start}-{end}")
    if first_needle not in ls[start - 1]:
        raise SystemExit(f"first-line mismatch {path}:{start}: {ls[start-1]!r}")
    if last_needle not in ls[end - 1]:
        raise SystemExit(f"last-line mismatch {path}:{end}: {ls[end-1]!r}")
    return f'#line {start} "{path.name}"\n' + "\n".join(ls[start - 1:end]) + "\n"

def bound(text):
    return text.replace("Engine &", "Fixture &").replace("DraftRunner &", "FixtureRunner &")

spec = y20 / "runtime/src/spec.cpp"
ri = y20 / "runtime/src/runtime_internal.hpp"
parts = [
    lines(spec, 12, 19, "static inline uint64_t mix64", "}"),
    lines(spec, 24, 38, "bool spec_greedy", "}"),
    lines(spec, 188, 216, "SpecVerifyMode spec_verify_mode", "}"),
    lines(spec, 944, 1076, "void TokenHistory::grow", "}"),
    lines(spec, 1078, 1091, "bool apply_external_seed", "}"),
    lines(spec, 1096, 1472, "void allocate_drafts", "}"),
    lines(eng, 1688, 1726, "static hm_engine_status_t batch_draft_counts", "}"),
]
(out / "logic.inc").write_text(bound("\n".join(parts)))
(out / "slotplan.inc").write_text(bound(lines(eng, 1866, 1894,
    "plan.slots.push_back(meta);", "}")))
(out / "types.inc").write_text(lines(ri, 1515, 1520,
    "uint32_t suffix_limit = 128, suffix_min = 4;", "uint32_t spec_max_active = 3, spec_multi_k = 2;"))

# Facts parsed/stamped from source for the C++ driver.
facts = {
    "H_SPEC_ENABLED_DEFAULT": "false",
    "H_TEMP_MIN": "0.0f",
    "H_TEMP_MAX": "2.0f",
    "H_TOPK_MAX": "129280u",
    "H_TOPP_MAX": "1.0f",
    "H_MAX_BATCH_SEQS_DEFAULT": "64u",
    "H_MAX_BATCH_SEQS_MAX": "256u",
    "H_SUFFIX_MAX_K_DEFAULT": "128u",
    "H_SUFFIX_MAX_K_MAX": "512u",
    "Y20_FAST_SHA": sha(dsp),
    "Y20_BASE_SHA": sha(y20_root / "base/runtime/src/dspine2.cpp"),
    "Y20_SPEC_SHA": sha(spec),
    "Y20_RI_SHA": sha(ri),
    "Y20_ENGINE_SHA": sha(eng),
    "Y20_FWD_SHA": sha(y20 / "runtime/src/forward.cpp"),
    "V_SPEC_SHA": sha(v / "runtime/src/spec.cpp"),
    "W_SPEC_SHA": sha(w / "runtime/src/spec.cpp"),
    "H_MAIN_SHA": sha(h_main),
    "G_MAIN_SHA": sha(g_main),
    "H_FFI_SHA": sha(h_ffi),
    "G_FFI_SHA": sha(g_ffi),
    "H_WIRE_SHA": sha(wire),
    "G_WIRE_SHA": sha(g_wire),
}
with (out / "facts.inc").open("w") as f:
    for k, val in facts.items():
        if k.endswith("_SHA"):
            f.write(f'[[maybe_unused]] constexpr const char* {k} = "{val}";\n')
        elif val.startswith('"'):
            f.write(f"[[maybe_unused]] constexpr const char* {k} = {val};\n")
        else:
            f.write(f"[[maybe_unused]] constexpr auto {k} = {val};\n")
    for key, path, needle in (
        ("LINE_H_SPEC_DEFAULT", h_main, spec_default),
        ("LINE_H_SEED_CALL", h_ffi, "let Some(seed) = self.ext.seed_drafts else {"),
        ("LINE_H_FLAGS", h_ffi, "flags: u32::from(self.spec_enabled),"),
        ("LINE_H_TEMP_DEFAULT", wire, "let temperature = request.temperature.unwrap_or(1.0);"),
        ("LINE_H_TOPK", wire, "if top_k > 129_280 {"),
        ("LINE_H_ACTIVE_DECODES", h_ffi, "if seq.prefill_done && seq.terminal.is_none() {"),
        ("LINE_Y20_FAST_GUARD", dsp, "if (ordered || k_out <= 64u || start == rows) return start;"),
        ("LINE_Y20_PASS1_CALL", dsp, "dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,"),
    ):
        f.write(f"constexpr unsigned {key} = {line_no(path, needle)}u;\n")

print("extract.py: source pins verified; planner slices written")
for k, val in facts.items():
    print(f"{k}={val if not val.startswith('\"') else val.strip(chr(34))}")
