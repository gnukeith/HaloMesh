"""Read-only verification of refmodel.py against the actual alias sources.

Default inputs (relative to the study cycle directory):
  W = ../reference-wave8   (v3d control plane + v7b kernels; PRIMARY port)
  V = ../reference-v8      (proposed v8 kernels + different gateway)

Writes results/source_check.json and exits non-zero on any checked mismatch.
Never writes to the reference trees.
"""

import hashlib
import json
import os
import re
import sys

import refmodel as R

CYCLE = "/tmp/hm-delivery-study.CoKUaGGX/review"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def find_int(text, pattern, label, errors):
    m = re.search(pattern, text)
    if not m:
        errors.append(f"missing pattern for {label}: {pattern}")
        return None
    return int(m.group(1))


def find_float(text, pattern, label, errors):
    m = re.search(pattern, text)
    if not m:
        errors.append(f"missing pattern for {label}: {pattern}")
        return None
    return float(m.group(1))


def main():
    W = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CYCLE, "reference-wave8")
    V = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CYCLE, "reference-v8")
    errors = []
    checks = []

    def check(name, got, want, src):
        ok = (got == want) if not isinstance(want, float) else (
            got is not None and abs(got - want) < 1e-9)
        checks.append({"name": name, "refmodel": want, "source": got,
                       "source_ref": src, "ok": ok})
        if not ok:
            errors.append(f"{name}: refmodel={want!r} source={got!r} ({src})")

    ri = os.path.join(W, "kernels/runtime/src/runtime_internal.hpp")
    sp = os.path.join(W, "kernels/runtime/src/spec.cpp")
    en = os.path.join(W, "kernels/runtime/src/engine.cpp")
    fw = os.path.join(W, "kernels/runtime/src/forward.cpp")
    sc = os.path.join(W, "control-plane/src/scheduler.rs")
    hd = os.path.join(W, "kernels/include/halomesh_engine.h")
    t_ri, t_sp, t_en, t_fw, t_sc, t_hd = map(read, (ri, sp, en, fw, sc, hd))

    # --- constant/field checks, wave8 ---
    ints = [
        ("kSpecBatchRows", r"constexpr uint32_t kSpecBatchRows = (\d+);",
         R.K_SPEC_BATCH_ROWS, "ri:110"),
        ("kSpecMaxDrafts", r"constexpr uint32_t kSpecMaxDrafts = (\d+);",
         R.K_SPEC_MAX_DRAFTS, "ri:123"),
        ("kSpecQMaxHeadRows", r"constexpr uint32_t kSpecQMaxHeadRows = (\d+);",
         R.K_SPEC_Q_MAX_HEAD_ROWS, "ri:133"),
        ("kSpecQSlabRows", r"constexpr uint32_t kSpecQSlabRows = (\d+);",
         R.K_SPEC_Q_SLAB_ROWS, "ri:134"),
        ("kMaxDraftBlock", r"constexpr uint32_t kMaxDraftBlock = (\d+);",
         R.K_MAX_DRAFT_BLOCK, "ri:102"),
        ("kDsparkSlots", r"constexpr uint32_t kDsparkSlots = (\d+);",
         R.K_DSPARK_SLOTS, "ri:131"),
        ("kDflySlots", r"constexpr uint32_t kDflySlots = (\d+);",
         R.K_DFLY_SLOTS, "ri:132"),
        ("kDflyRows", r"constexpr unsigned kDflyRows = (\d+);",
         R.K_DFLY_ROWS, "ri:70"),
        ("kDspine2Slots", r"constexpr uint32_t kDspine2Slots = (\d+);",
         R.K_DSPINE2_SLOTS, "ri:85"),
        ("kDspine2Rows", r"constexpr unsigned kDspine2Rows = (\d+);",
         R.K_DSPINE2_ROWS, "ri:72"),
        ("kDspine2Block", r"constexpr int kDspine2Block = (\d+);",
         R.K_DSPINE2_BLOCK, "ri:71"),
        ("kDspine2HybridMaxRows", r"constexpr uint32_t kDspine2HybridMaxRows = (\d+);",
         R.K_DSPINE2_HYBRID_MAX_ROWS, "ri:86"),
        ("kMtpBlock", r"constexpr int kMtpBlock = (\d+);", R.K_MTP_BLOCK, "ri:69"),
        ("kVocab", r"constexpr int kVocab = (\d+);", R.K_VOCAB, "ri:37"),
        ("kLayers", r"constexpr int kLayers = (\d+);", R.K_LAYERS, "ri:40"),
        ("kWindow", r"constexpr int kWindow = (\d+);", R.K_WINDOW, "ri:56"),
        ("kDraftBackoffRejects", r"constexpr unsigned kDraftBackoffRejects = (\d+);",
         R.DRAFT_BACKOFF_REJECTS, "ri:128"),
        ("kDraftProbeSteps", r"constexpr uint16_t kDraftProbeSteps = (\d+);",
         R.DRAFT_PROBE_STEPS, "ri:129"),
        ("suffix_limit_default", r"uint32_t suffix_limit = (\d+), suffix_min = (\d+);",
         R.DEFAULT_SUFFIX_LIMIT, "ri:1507"),
        ("spec_max_active_default", r"uint32_t spec_max_active = (\d+), spec_multi_k = (\d+);",
         R.DEFAULT_SPEC_MAX_ACTIVE, "ri:1512"),
        ("DRR_QUANTUM_TOKENS", r"pub const DRR_QUANTUM_TOKENS: u32 = (\d+);",
         R.DRR_QUANTUM_TOKENS, "sc:32"),
        ("MAX_VERIFY_TOKENS_PER_SLOT", r"pub const MAX_VERIFY_TOKENS_PER_SLOT: u32 = (\d+);",
         R.MAX_VERIFY_TOKENS_PER_SLOT, "sc:34"),
        ("MAX_VERIFY_TOKENS_PER_BATCH", r"pub const MAX_VERIFY_TOKENS_PER_BATCH: u32 = (\d+);",
         R.MAX_VERIFY_TOKENS_PER_BATCH, "sc:35"),
        ("DEFAULT_FAIRNESS_LEAD_CAP", r"pub const DEFAULT_FAIRNESS_LEAD_CAP: u32 = (\d+);",
         R.DEFAULT_FAIRNESS_LEAD_CAP, "sc:42"),
        ("DEFAULT_SUFFIX_MAX_K", r"pub const DEFAULT_SUFFIX_MAX_K: u32 = (\d+);",
         R.DEFAULT_SUFFIX_LIMIT, "sc:39"),
        ("MAX_SUFFIX_K", r"pub const MAX_SUFFIX_K: u32 = (\d+);", 512, "sc:40"),
        ("HM_STEP_MAX_SLOTS", r"#define HM_STEP_MAX_SLOTS (\d+)u", R.HM_STEP_MAX_SLOTS, "hd:16"),
        ("HM_STEP_PREFILL_RING_TOKENS", r"#define HM_STEP_PREFILL_RING_TOKENS (\d+)u",
         R.K_MAX_ROWS, "hd:20"),
    ]
    for name, pat, want, src in ints:
        text = {"ri": t_ri, "sc": t_sc, "hd": t_hd}[src[:2]]
        got = find_int(text, pat, name, errors)
        if name == "suffix_limit_default":
            # second capture is suffix_min
            got = find_int(text, r"uint32_t suffix_limit = (\d+)", name, errors)
            check("suffix_min_default",
                  find_int(text, r"suffix_limit = \d+, suffix_min = (\d+)",
                           "suffix_min", errors), R.DEFAULT_SUFFIX_MIN, "ri:1507")
        if name == "spec_max_active_default":
            got = find_int(text, r"spec_max_active = (\d+)", name, errors)
            check("spec_multi_k_default",
                  find_int(text, r"spec_max_active = \d+, spec_multi_k = (\d+)",
                           "spec_multi_k", errors), R.DEFAULT_SPEC_MULTI_K, "ri:1512")
        check(name, got, want, src)

    # float / behavioural tokens
    check("kDraftBackoffEma",
          find_float(t_ri, r"constexpr float kDraftBackoffEma = ([0-9.]+)f;", "ema", errors),
          R.DRAFT_BACKOFF_EMA, "ri:127")
    check("ema_accept_init",
          find_float(t_ri, r"float ema_accept = ([0-9.]+)f;", "ema_init", errors),
          R.EMA_ACCEPT_INIT, "ri:622")
    check("observe_alpha",
          find_float(t_ri, r"ema_accept \+= ([0-9.]+)f\*\(float\(emitted\)-ema_accept\);",
                     "observe_alpha", errors), 0.25, "ri:672")
    check("draft_cap_1.75", 1.75 if "ema_accept < 1.75f" in t_ri else None, 1.75, "ri:660")
    check("draft_cap_2.3", 2.3 if "ema_accept <= 2.3f" in t_ri else None, 2.3, "ri:661")
    check("adaptive_true_default",
          "hip_graphs = true, adaptive = true" in t_ri, True, "ri:1520")
    check("suffix_rule_S1188",
          "n >= 6 || (n >= 4 && s->ema_accept < float(n))" in t_sp, True, "sp:1165")
    check("ngram_graded_caps",
          "best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u" in t_sp, True, "sp:997")
    check("allocate_drafts_ratio",
          "s.weight*(1+best->granted) > best->weight*(1+s.granted)" in t_sp, True, "sp:1108")
    check("spec_q_per_seq_block",
          "count > kMaxDraftBlock" in t_sp, True, "sp:49")
    check("spec_q_slab_headroom",
          "std::popcount(~e.spec_q_slab_mask)) < count" in t_sp, True, "sp:52")
    check("spec_verify_plan_bounds",
          "std::min<uint32_t>({K + 1u, kSpecMaxRows, ctx_rem, out_rem})" in t_sp,
          True, "sp:210")
    check("greedy_commit_count",
          "std::min(rows, remaining)" in t_ri and "target[r] != drafts[r]" in t_ri,
          True, "ri:1654")
    check("dense_q_reserve_count_minus_1",
          "reserve(size_t(count - 1) * kVocab)" in t_fw, True, "fw:3038")
    check("dense_q_reserve_packed_k",
          "reserve(size_t(k) * kVocab)" in t_sp, True, "sp:1126")
    check("valid_spec_batch_bounds",
          "plan.rows.size() > kSpecBatchRows" in t_en and "slot.token_count > kSpecMaxRows" in t_en,
          True, "en:1475")
    check("plan_parse_spec_bound",
          "nrows > (nslots == 1 ? kSpecMaxRows : kSpecBatchRows)" in t_en,
          True, "en:1526")
    check("batch_draft_counts_early_return",
          "if (batch.n_slots < 2) return HM_ENGINE_OK;" in t_en, True, "en:1596")
    check("batch_draft_counts_budget",
          "kSpecBatchRows-prefill-decodes" in t_en, True, "en:1629")
    check("scheduler_adaptive_kstar",
          "q64::from(acceptance_permille.min(1000)) * q64::from(max_k)) / 1000" in t_sc.replace("u64", "q64"),
          True, "sc:319")
    check("fairness_lead_allow_B185",
          "pub fn fairness_lead_allow" in read(os.path.join(W, "control-plane/core/src/budget.rs")),
          True, "bud:185")
    check("decode_floor_400",
          "const FLOOR: usize = 400;" in t_sc and "Duration::from_secs(10)" in t_sc,
          True, "sc:657")

    # --- alias separation: primary port is wave8; v8 spec path must be identical, but
    # gateway/pacing and engram kernels genuinely differ -> do not conflate.
    files = ["kernels/runtime/src/runtime_internal.hpp",
             "kernels/runtime/src/spec.cpp",
             "kernels/runtime/src/engine.cpp",
             "kernels/runtime/src/forward.cpp",
             "control-plane/src/scheduler.rs"]
    hashes = {}
    for f in files:
        hashes[f] = {"wave8": sha(os.path.join(W, f)),
                     "v8": sha(os.path.join(V, f))}
        hashes[f]["same"] = hashes[f]["wave8"] == hashes[f]["v8"]
    check("alias_spec_cpp_identical", hashes["kernels/runtime/src/spec.cpp"]["same"],
          True, "alias sha256")
    check("alias_scheduler_differs",
          hashes["control-plane/src/scheduler.rs"]["same"], False, "alias sha256")
    check("alias_spec_batch_draft_counts_same_text",
          ("static hm_engine_status_t batch_draft_counts(" in read(os.path.join(V, "kernels/runtime/src/engine.cpp"))
           and "kSpecBatchRows-prefill-decodes" in read(os.path.join(V, "kernels/runtime/src/engine.cpp"))),
          True, "v8 en:1594")
    # constants identical in both aliases
    v_ri = read(os.path.join(V, "kernels/runtime/src/runtime_internal.hpp"))
    for pat in ("kSpecBatchRows = 576", "kSpecMaxDrafts = 512", "kSpecQSlabRows = 64",
                "spec_max_active = 3, spec_multi_k = 2"):
        check(f"v8_has[{pat}]", pat in v_ri, True, "v8 ri")
    check("v8_ngram_graded_caps",
          "best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u"
          in read(os.path.join(V, "kernels/runtime/src/spec.cpp")), True, "v8 sp")

    out = {
        "wave8": W, "v8": V,
        "primary_alias": "reference-wave8",
        "checks": checks,
        "errors": errors,
        "hashes": hashes,
        "alias_differences": {
            "spec.cpp": "identical (all steady-decode draft/verify logic shared)",
            "engine.cpp": "engram allgather only; batch_draft_counts identical",
            "runtime_internal.hpp": "engram allgather fields only; all spec constants identical",
            "forward.cpp": "engram allgather path; spec_verify/dense-q fallback unchanged",
            "scheduler.rs": "DecodeWindow pacing differs (wave8 record_if_active/slack with "
                            "tok_per_step vs v8 older grant); constants FLOOR/WINDOW/draft caps same",
        },
    }
    os.makedirs("results", exist_ok=True)
    with open("results/source_check.json", "w") as f:
        json.dump(out, f, indent=1)
    n_ok = sum(1 for c in checks if c["ok"])
    print(f"source_check: {n_ok}/{len(checks)} checks ok, {len(errors)} errors")
    for e in errors:
        print("  ERROR:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
