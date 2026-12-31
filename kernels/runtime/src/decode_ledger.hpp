#pragma once
// Opt-in host-side solo decode ledger: records mode selectors and the
// kernel path a step's row count selects, without touching the GPU stream
// or adding synchronization. Thresholds mirror the runtime sources cited
// beside each helper; update both together.

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace hmrt {
namespace ledger {

constexpr uint32_t kWindow = 128;
constexpr uint32_t kIndexTopK = 512;
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kDecodeRows[] = {1, 6, 8, 12, 16};
constexpr uint32_t kEngramChunkRows = 256;

struct ModeSelectors {
    bool spec_flags = false;
    uint32_t suffix_limit = 128;
    uint32_t suffix_min = 4;
    uint32_t dspine2_k = kMaxDraftBlock;
    float dspine2_min_cum_prob = 0.30f;
    uint32_t spec_max_active = 3;
    uint32_t spec_multi_k = 2;
    uint32_t grouped_min = 65;
    bool adaptive = true;
    bool hip_graphs = true;
    bool cp_graph = false;
    bool tier1_fusions = false;
    bool pair_qkv = true;
    bool yoco_skip = true;
    bool kv_unpack_reuse = true;
    bool gpu_spin_sync = true;
    bool rdma_zerocopy = true;
};

inline bool parse_number(const char *v, uint32_t &x, uint32_t lo, uint32_t hi) {
    if (!v) return true;
    const char *end = v + std::strlen(v);
    auto r = std::from_chars(v, end, x);
    return r.ec == std::errc{} && r.ptr == end && x >= lo && x <= hi;
}

inline bool parse_ratio(const char *v, float &x) {
    if (!v) return true;
    const char *end = v + std::strlen(v);
    if (v == end || v[0] == '-') return false;
    auto r = std::from_chars(v, end, x);
    return r.ec == std::errc{} && r.ptr == end && std::isfinite(x) && x >= 0.f && x <= 1.f;
}

// Mirrors runtime_options() in kernels/runtime/src/engine.cpp:1017-1072.
inline bool apply_env(ModeSelectors &m, const char *(*lookup)(const char *)) {
    uint32_t zero = 1, ping = 1, full = 0, graphs = 1, adaptive = 1, spin = 1;
    uint32_t yoco = 1, pair = 1, cp = 0, tier1 = 0, kv_reuse = 1;
    uint32_t suffix = m.suffix_limit, suffix_min = m.suffix_min, dspine2 = m.dspine2_k;
    uint32_t active = m.spec_max_active, multi = m.spec_multi_k, grouped = m.grouped_min;
    if (!parse_number(lookup("HALOMESH_KV_UNPACK_REUSE"), kv_reuse, 0, 1) ||
        !parse_number(lookup("HALOMESH_YOCO_SKIP"), yoco, 0, 1) ||
        !parse_number(lookup("HALOMESH_V16_PAIR_QKV"), pair, 0, 1) ||
        !parse_number(lookup("HALOMESH_CP_GRAPH"), cp, 0, 1) ||
        !parse_number(lookup("HALOMESH_TIER1_FUSIONS"), tier1, 0, 1) ||
        !parse_number(lookup("HALOMESH_RDMA_ZEROCOPY"), zero, 0, 1) ||
        !parse_number(lookup("HALOMESH_GPU_SPIN_SYNC"), spin, 0, 1) ||
        !parse_number(lookup("HALOMESH_HIP_GRAPHS"), graphs, 0, 1) ||
        !parse_number(lookup("HALOMESH_BATCH_SPEC_ADAPTIVE"), adaptive, 0, 1) ||
        !parse_number(lookup("HALOMESH_PREFILL_PINGPONG"), ping, 0, 1) ||
        !parse_number(lookup("HALOMESH_MOE_GROUPED_MIN_M"), grouped, 17, 576) ||
        !parse_number(lookup("HALOMESH_DSPINE2_K"), dspine2, 1, kMaxDraftBlock) ||
        !parse_number(lookup("HALOMESH_SPEC_MAX_ACTIVE"), active, 1, 256) ||
        !parse_number(lookup("HALOMESH_SPEC_MULTI_K"), multi, 0, kMaxDraftBlock) ||
        !parse_number(lookup("HALOMESH_SUFFIX_MAX_K"), suffix, 0, kSpecMaxDrafts) ||
        !parse_number(lookup("HALOMESH_SUFFIX_MIN_MATCH"), suffix_min, 4, 12) ||
        !parse_ratio(lookup("HALOMESH_DSPINE2_MIN_CUM_PROB"), m.dspine2_min_cum_prob))
        return false;
    if (tier1 && cp) return false;
    m.suffix_limit = suffix;
    m.suffix_min = suffix_min;
    m.dspine2_k = dspine2;
    m.spec_max_active = active;
    m.spec_multi_k = multi;
    m.grouped_min = grouped;
    m.adaptive = adaptive != 0;
    m.hip_graphs = graphs != 0;
    m.cp_graph = cp != 0;
    m.tier1_fusions = tier1 != 0;
    m.pair_qkv = pair != 0;
    m.yoco_skip = yoco != 0;
    m.kv_unpack_reuse = kv_reuse != 0;
    m.gpu_spin_sync = spin != 0;
    m.rdma_zerocopy = zero != 0;
    (void)ping;
    (void)full;
    return true;
}

// ProjectionSlice::launch (kernels/runtime/src/runtime_internal.hpp:1776-1785).
inline uint32_t projection_launch(uint32_t live, uint32_t original, bool fp8) {
    uint32_t limit = fp8 ? 64 : 16;
    if (!live || live >= original || live > limit || (!fp8 && original <= limit)) return live;
    return original < limit + 1 ? original : limit + 1;
}

// gemm_cols (kernels/hip/formats.hpp:32-37).
inline uint32_t gemm_cols(uint32_t m, uint32_t n) {
    uint64_t tiles = uint64_t((m + 63) / 64) * ((n + 127) / 128);
    if (m <= 32 || (m <= 64 && tiles < 32)) return 16;
    return m <= 64 || tiles < 32 ? 64 : 128;
}

// decode_shape (kernels/runtime/src/runtime_internal.hpp:1147-1153).
inline int decode_shape(uint32_t rows, uint32_t pos) {
    if (uint64_t(pos) + rows <= kIndexTopK)
        for (unsigned i = 0; i < sizeof(kDecodeRows) / sizeof(kDecodeRows[0]); ++i)
            if (rows == kDecodeRows[i]) return int(i);
    return -1;
}

// attention_keys (kernels/hip/pages.hpp:14-17).
inline unsigned attention_keys(uint32_t m, uint32_t heads) {
    if (heads < 16) return 0;
    return m >= 16 ? 16 : 32;
}

// Shared-bank query width for a run (forward.cpp:1081-1085).
inline uint32_t shared_attention_width(uint32_t p0, uint32_t rows, uint32_t cr) {
    uint32_t end = p0 + rows;
    uint32_t n_run = cr ? end / cr : 0;
    uint32_t win = end < kWindow ? end : kWindow;
    return win + (n_run < kIndexTopK ? n_run : kIndexTopK);
}

inline uint32_t single_query_width(uint32_t pos, uint32_t cr) {
    uint32_t win = pos + 1 < kWindow ? pos + 1 : kWindow;
    uint32_t n_row = cr ? (pos + 1) / cr : 0;
    return win + (n_row < kIndexTopK ? n_row : kIndexTopK);
}

// journal_restore_count (kernels/runtime/src/runtime_internal.hpp:1602-1604).
inline uint32_t journal_restore_count(uint32_t rejected) {
    return rejected < kWindow ? rejected : kWindow;
}

enum Cliff : uint32_t {
    kCliffEngramM = 1u << 0,
    kCliffF8LinearM = 1u << 1,
    kCliffBf16Gt16 = 1u << 2,
    kCliffMoeGt16 = 1u << 3,
    kCliffMoeGrouped = 1u << 4,
    kCliffAttentionPrefill = 1u << 5,
    kCliffPairedQkvOff = 1u << 6,
    kCliffGraphEligible = 1u << 7,
    kCliffAttentionKeys16 = 1u << 8,
    kCliffJournalClamp = 1u << 9,
};

struct StepInputs {
    uint32_t rows = 1;
    uint32_t original = 1;
    uint32_t p0 = 0;
    uint32_t heads = 24;
    uint32_t cr = 0;
    bool fp8_dense = false;
    bool fp8_wo_a = true;
    bool u2_experts = false;
    bool n_image_rows = false;
    uint32_t slots = 1;
    uint32_t slot_kind = 0;
    bool spec_verify = false;
    bool has_captures = false;
    uint32_t wo_a_n = 1024;
};

struct KernelPath {
    std::string dense_bf16;
    std::string dense_f8;
    std::string engram;
    std::string wo_a;
    std::string moe;
    std::string attention;
    int graph_shape = -1;
    uint32_t cliffs = 0;
};

inline KernelPath classify(const StepInputs &in, const ModeSelectors &m) {
    KernelPath out;
    uint32_t rows = in.rows;
    uint32_t original = in.original;

    // dense.hip dispatch_dense/launch_prefill + forward.cpp:37-67.
    uint32_t bf16_m = projection_launch(rows, original, false);
    out.dense_bf16 = bf16_m == 1 ? "gemv" : bf16_m <= 16 ? "dense_rows" : "prefill_wmma";
    if (bf16_m > 16) out.cliffs |= kCliffBf16Gt16;

    // linear.hip:630-652, 692-704; forward.cpp:54-63.
    if (in.fp8_dense) {
        uint32_t f8_m = projection_launch(rows, original, true);
        out.dense_f8 = f8_m == 1 ? "gemv" : "wmma_gemm";
        if (f8_m > 1) out.cliffs |= kCliffF8LinearM;
    } else {
        out.dense_f8 = "n/a";
    }

    // forward.cpp:411-414 -> hm_fp8_ue8m0_gemm_wmma_bf16 (linear.hip:675-679, 630-652).
    out.engram = rows == 1 ? "fp8_gemv" : "fp8_wmma_gemm";
    if (rows > 1) out.cliffs |= kCliffEngramM;

    // forward.cpp:178-184; linear.hip:2678-2720.
    if (in.fp8_wo_a) {
        if (rows == 1) out.wo_a = "grouped_gemv";
        else if (rows <= 16) out.wo_a = "grouped_fp8_rows";
        else if (rows <= 48 || (rows <= 64 && gemm_cols(rows, in.wo_a_n) == 16))
            out.wo_a = "grouped_fp8_tile";
        else out.wo_a = "grouped_gemm";
    } else {
        out.wo_a = "bf16_" + out.dense_bf16;
    }

    // forward.cpp:1294-1385.
    if (original >= m.grouped_min) {
        out.moe = "grouped_prefill";
        out.cliffs |= kCliffMoeGrouped;
    } else if (original > 1) {
        bool fused_dedup = (m.tier1_fusions || !in.u2_experts) && !in.n_image_rows &&
                           rows >= 2 && original <= 16;
        out.moe = fused_dedup ? "dedup_schedule" : "dedup";
        if (rows > 16) out.cliffs |= kCliffMoeGt16;
    } else {
        bool fused_m1 = m.tier1_fusions && !in.n_image_rows && rows == 1 && original == 1;
        out.moe = fused_m1 ? "persistent_fast_route" : "persistent_fast";
    }

    // attention.hip:393-404; forward.cpp:1036-1210; runtime_internal.hpp:1147-1153.
    if (rows == 1) {
        uint32_t width = single_query_width(in.p0, in.cr);
        if (attention_keys(rows, in.heads) == 0) out.attention = "attention";
        else {
            out.attention = std::string(m.tier1_fusions ? "decode_kv_prep_m1+" : "attention_kv_build+") +
                            "attention_heads<" + std::to_string(attention_keys(rows, in.heads)) + ">";
        }
        (void)width;
    } else {
        uint32_t width = shared_attention_width(in.p0, rows, in.cr);
        if (rows > 16 && in.heads > 16 && width >= 256) {
            out.attention = "attention_prefill";
            out.cliffs |= kCliffAttentionPrefill;
        } else if (attention_keys(rows, in.heads) == 0) {
            out.attention = "attention";
        } else {
            unsigned keys = attention_keys(rows, in.heads);
            out.attention = std::string("shared_bank+attention_heads<") + std::to_string(keys) + ">";
            if (keys == 16) out.cliffs |= kCliffAttentionKeys16;
        }
    }
    if (m.pair_qkv && original > 16) out.cliffs |= kCliffPairedQkvOff;

    // graph_shape (forward.cpp:1400-1408).
    if (m.hip_graphs && in.slots == 1 && in.slot_kind == 0 && !in.n_image_rows &&
        in.spec_verify == (rows > 1) && !in.has_captures) {
        out.graph_shape = decode_shape(rows, in.p0);
        if (out.graph_shape >= 0) out.cliffs |= kCliffGraphEligible;
    }
    return out;
}

// Per-step draft observation. Keep raw native source flags separate from the
// mapped divergence-record/1 label (schema rev 03:36Z).
enum NativeDraftSource : uint32_t {
    kNativeTemplate = 1u << 0,    // gateway HM_DRAFT_SOURCE_TEMPLATE (2)
    kNativeSuffixStore = 1u << 1, // gateway HM_DRAFT_SOURCE_SUFFIX (1)
    kNativeNgram = 1u << 2,       // native ngram_draft path (spec.cpp:976-998,1085)
    kNativeLearned = 1u << 3,     // learned DSpine2 draft (no external seed)
};

struct DraftObservation {
    bool observed = false;        // true only when the executed route was recorded
    uint32_t native_mask = 0;     // bitmask of NativeDraftSource used in this step
    uint32_t suffix_store_hits = 0; // gateway suffix-store hits only
    std::string raw = "";         // verbatim per-draft native source/flags for mixed steps
};

inline std::string native_sources_raw(uint32_t mask) {
    std::string s;
    auto add = [&](uint32_t bit, const char *name) {
        if (!(mask & bit)) return;
        if (!s.empty()) s += ",";
        s += name;
    };
    add(kNativeTemplate, "HM_DRAFT_SOURCE_TEMPLATE=2");
    add(kNativeSuffixStore, "HM_DRAFT_SOURCE_SUFFIX=1");
    add(kNativeNgram, "native_ngram");
    add(kNativeLearned, "learned");
    return s;
}

// Maps an observed route to the schema label. Unobserved routes are "unknown";
// never infer from seed=0 or any missing field.
inline const char *draft_source_label(bool observed, uint32_t mask) {
    if (!observed) return "unknown";
    if (!mask) return "none";
    if ((mask & (mask - 1)) == 0) {
        switch (mask) {
        case kNativeTemplate: return "template";
        case kNativeSuffixStore: return "suffix_store";
        case kNativeNgram: return "native_ngram";
        case kNativeLearned: return "learned";
        default: break;
        }
    }
    return "mixed";
}

struct StepRecord {
    uint64_t step_id = 0;
    bool route_observed = false;
    std::string draft_source = "unknown";
    uint32_t suffix_store_hits = 0;
    std::string native_sources_raw;
    uint32_t verify_count = 0;
    uint32_t verify_row_count = 0;
    uint32_t valid_rows = 0;
    uint32_t rejected_count = 0;
    uint32_t journal_restore = 0;
    uint32_t cr = 0;
    KernelPath path; // static prediction from classify(), not an observed trace
};

inline StepRecord record_step(const StepInputs &in, const ModeSelectors &m, uint64_t step_id,
                              const DraftObservation &obs, uint32_t valid_rows,
                              uint32_t verify_row_count) {
    StepRecord r;
    r.step_id = step_id;
    r.route_observed = obs.observed;
    r.draft_source = draft_source_label(obs.observed, obs.native_mask);
    r.suffix_store_hits = obs.suffix_store_hits;
    r.native_sources_raw = obs.observed
        ? (obs.raw.empty() ? native_sources_raw(obs.native_mask) : obs.raw)
        : std::string();
    r.verify_count = in.rows;
    r.verify_row_count = verify_row_count;
    r.valid_rows = valid_rows;
    r.rejected_count = valid_rows < in.rows ? in.rows - valid_rows : 0;
    r.journal_restore = r.rejected_count ? journal_restore_count(r.rejected_count) : 0;
    r.cr = in.cr;
    r.path = classify(in, m);
    if (r.journal_restore < r.rejected_count) r.path.cliffs |= kCliffJournalClamp;
    return r;
}

inline std::string json_escape(const std::string &v) {
    std::string out;
    out.reserve(v.size() + 8);
    for (char c : v) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

inline std::string format_jsonl(const StepRecord &r) {
    std::string s;
    s.reserve(640);
    s += "{\"step_id\":" + std::to_string(r.step_id);
    s += ",\"route_observed\":" + std::string(r.route_observed ? "true" : "false");
    s += ",\"draft_source\":\"" + r.draft_source + "\"";
    s += ",\"suffix_store_hits\":";
    if (r.route_observed) s += std::to_string(r.suffix_store_hits);
    else s += "null";
    s += ",\"native_sources_raw\":";
    if (r.route_observed) s += "\"" + json_escape(r.native_sources_raw) + "\"";
    else s += "null";
    s += ",\"verify_count\":" + std::to_string(r.verify_count);
    s += ",\"verify_row_count\":" + std::to_string(r.verify_row_count);
    s += ",\"valid_rows\":" + std::to_string(r.valid_rows);
    s += ",\"rejected_count\":" + std::to_string(r.rejected_count);
    s += ",\"journal_restore_count\":" + std::to_string(r.journal_restore);
    s += ",\"cr\":" + std::to_string(r.cr);
    s += ",\"graph_shape\":" + std::to_string(r.path.graph_shape);
    s += ",\"cliffs\":" + std::to_string(r.path.cliffs);
    s += ",\"kernel_path_observed\":false";
    s += ",\"kernel_path_static\":{\"dense_bf16\":\"" + r.path.dense_bf16 +
         "\",\"dense_f8\":\"" + r.path.dense_f8 +
         "\",\"engram\":\"" + r.path.engram +
         "\",\"wo_a\":\"" + r.path.wo_a +
         "\",\"moe\":\"" + r.path.moe +
         "\",\"attention\":\"" + r.path.attention + "\"}}";
    return s;
}

/* ---------------- HALO-17 draft-mode selector (Track A Wave-4) ---------------- */
// Unset legacy preserves current behavior. Strict arms isolate drafting:
// off (no drafting or predecessor work), suffix_only (no learned/offer/predecessor),
// learned_dspine2_only (no gateway seed/store/template/ngram; requires dspine2),
// hybrid (explicit extension: suffix-first plus learned fallback and predecessor).
enum class DraftMode : uint32_t {
    Legacy = 0,
    Off = 1,
    SuffixOnly = 2,
    LearnedDspine2Only = 3,
    Hybrid = 4,
};
constexpr uint32_t kSuffixSourceTemplate = 1u;
constexpr uint32_t kSuffixSourceStore = 2u;
constexpr uint32_t kSuffixSourceNgram = 4u;
constexpr uint32_t kSuffixSourcesAll = 7u;

struct DraftPolicy {
    bool valid = false;
    DraftMode mode = DraftMode::Legacy;
    uint32_t suffix_sources = kSuffixSourcesAll;
};

inline const char *draft_mode_name(DraftMode m) {
    switch (m) {
    case DraftMode::Legacy: return "legacy";
    case DraftMode::Off: return "off";
    case DraftMode::SuffixOnly: return "suffix_only";
    case DraftMode::LearnedDspine2Only: return "learned_dspine2_only";
    case DraftMode::Hybrid: return "hybrid";
    }
    return "unknown";
}

inline bool parse_draft_mode(const char *v, DraftMode &out) {
    if (!v) {
        out = DraftMode::Legacy;
        return true;
    }
    if (!*v) return false;
    std::string_view s(v);
    if (s == "legacy") out = DraftMode::Legacy;
    else if (s == "off") out = DraftMode::Off;
    else if (s == "suffix_only" || s == "suffix") out = DraftMode::SuffixOnly;
    else if (s == "learned_dspine2_only" || s == "learned") out = DraftMode::LearnedDspine2Only;
    else if (s == "hybrid") out = DraftMode::Hybrid;
    else return false;
    return true;
}

inline bool parse_draft_suffix_sources(const char *v, uint32_t &out) {
    out = kSuffixSourcesAll;
    if (!v || !*v) return true;
    std::string_view s(v);
    uint32_t mask = 0;
    size_t pos = 0;
    for (;;) {
        size_t comma = s.find(',', pos);
        std::string_view tok = s.substr(pos, comma == std::string_view::npos ? s.size() - pos
                                                                            : comma - pos);
        if (tok.empty()) return false;
        uint32_t bit = 0;
        if (tok == "template") bit = kSuffixSourceTemplate;
        else if (tok == "suffix_store") bit = kSuffixSourceStore;
        else if (tok == "native_ngram") bit = kSuffixSourceNgram;
        else return false;
        if (mask & bit) return false;
        mask |= bit;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (!mask) return false;
    out = mask;
    return true;
}

inline DraftPolicy derive_draft_policy(const char *mode_env, const char *sources_env) {
    DraftPolicy p;
    if (!parse_draft_mode(mode_env, p.mode)) return p;
    uint32_t sources = kSuffixSourcesAll;
    if (!parse_draft_suffix_sources(sources_env, sources)) return p;
    const bool sources_set = sources_env && *sources_env;
    if (p.mode != DraftMode::SuffixOnly && p.mode != DraftMode::Hybrid) {
        if (sources_set) return p;
        p.suffix_sources = kSuffixSourcesAll;
    } else {
        p.suffix_sources = sources;
    }
    p.valid = true;
    return p;
}

inline bool draft_mode_allows_suffix(DraftMode m) {
    return m == DraftMode::Legacy || m == DraftMode::SuffixOnly || m == DraftMode::Hybrid;
}
inline bool draft_mode_allows_learned(DraftMode m) {
    return m == DraftMode::Legacy || m == DraftMode::LearnedDspine2Only || m == DraftMode::Hybrid;
}
inline bool draft_seed_source_allowed(DraftMode m, uint32_t sources, uint32_t wire_source) {
    switch (m) {
    case DraftMode::Legacy:
        return wire_source >= 1u && wire_source <= 3u;
    case DraftMode::Hybrid:
    case DraftMode::SuffixOnly:
        if (wire_source == 2u) return (sources & kSuffixSourceTemplate) != 0;
        if (wire_source == 1u) return (sources & kSuffixSourceStore) != 0;
        return false;
    default:
        return false;
    }
}

// Internal origin bits mirror HALO-11 NativeDraftSource (kNative*) and stay
// distinct from the wire HM_DRAFT_SOURCE_* values; pool is internal-only.
constexpr uint32_t kOriginTemplate = kNativeTemplate;
constexpr uint32_t kOriginSuffixStore = kNativeSuffixStore;
constexpr uint32_t kOriginNgram = kNativeNgram;
constexpr uint32_t kOriginLearned = kNativeLearned;
constexpr uint32_t kOriginPool = 1u << 4;
constexpr uint32_t kOriginMask = 31u;
constexpr uint32_t kMaxLedgerOrigin = 15u;

inline bool draft_origin_allowed(DraftMode m, uint32_t sources, uint32_t origin) {
    if (!origin) return true;
    if (m == DraftMode::Legacy) return true;
    if (m == DraftMode::Off) return false;
    if (m == DraftMode::LearnedDspine2Only) return origin == kOriginLearned;
    const uint32_t allowed = m == DraftMode::Hybrid
        ? (kOriginTemplate | kOriginSuffixStore | kOriginNgram | kOriginLearned)
        : (kOriginTemplate | kOriginSuffixStore | kOriginNgram);
    if (origin & ~allowed) return false;
    if ((origin & kOriginTemplate) && !(sources & kSuffixSourceTemplate)) return false;
    if ((origin & kOriginSuffixStore) && !(sources & kSuffixSourceStore)) return false;
    if ((origin & kOriginNgram) && !(sources & kSuffixSourceNgram)) return false;
    return true;
}

inline uint32_t origin_from_wire_source(uint32_t wire_source) {
    switch (wire_source) {
    case 2u: return kOriginTemplate;
    case 1u: return kOriginSuffixStore;
    case 3u: return kOriginPool;
    default: return 0;
    }
}
inline const char *origin_label(bool observed, uint32_t origin) {
    if (!observed) return "unknown";
    if (!origin) return "none";
    if ((origin & (origin - 1)) == 0) {
        switch (origin) {
        case kOriginTemplate: return "template";
        case kOriginSuffixStore: return "suffix_store";
        case kOriginNgram: return "native_ngram";
        case kOriginLearned: return "learned";
        default: return "unknown";
        }
    }
    return "mixed";
}
inline std::string origin_sources_raw(uint32_t origin) {
    std::string s;
    auto add = [&](uint32_t bit, const char *name) {
        if (!(origin & bit)) return;
        if (!s.empty()) s += ",";
        s += name;
    };
    add(kOriginTemplate, "HM_DRAFT_SOURCE_TEMPLATE=2");
    add(kOriginSuffixStore, "HM_DRAFT_SOURCE_SUFFIX=1");
    add(kOriginNgram, "native_ngram");
    add(kOriginLearned, "learned");
    add(kOriginPool, "HM_DRAFT_SOURCE_POOL=3");
    return s;
}

/* ---------------- Actual graph replay path (host-visible) ---------------- */
enum ReplayPath : uint8_t {
    kReplayEager = 0,
    kReplayEagerWarmup = 1,
    kReplayDecodeGraphCapture = 2,
    kReplayDecodeGraphReplay = 3,
    kReplayCpGraphCapture = 4,
    kReplayCpGraphReplay = 5,
};

inline const char *replay_path_name(uint8_t p) {
    switch (p) {
    case kReplayEager: return "eager";
    case kReplayEagerWarmup: return "eager_warmup";
    case kReplayDecodeGraphCapture: return "decode_graph_capture";
    case kReplayDecodeGraphReplay: return "decode_graph_replay";
    case kReplayCpGraphCapture: return "cp_graph_capture";
    case kReplayCpGraphReplay: return "cp_graph_replay";
    }
    return "eager";
}

// Pure model of the decode/CP graph path transitions used by host tests:
// cold eager warmup -> capture+replay -> steady replay, plus invalidation.
struct GraphPathState {
    bool warmed = false;
    bool decode_graph_ready = false;
    bool cp_graph_ready = false;
    uint8_t path = kReplayEager;
    int graph_id = -1;

    void begin_step() {
        path = kReplayEager;
        graph_id = -1;
    }
    void note_eager_warmup() {
        path = kReplayEagerWarmup;
        graph_id = -1;
    }
    void note_decode_capture(int shape) {
        path = kReplayDecodeGraphCapture;
        graph_id = shape;
        decode_graph_ready = true;
        warmed = true;
    }
    void note_decode_replay(int shape) {
        if (path != kReplayDecodeGraphCapture) path = kReplayDecodeGraphReplay;
        graph_id = shape;
    }
    void note_cp_capture(int shape) {
        path = kReplayCpGraphCapture;
        graph_id = shape;
        cp_graph_ready = true;
    }
    void note_cp_replay(int shape) {
        if (path != kReplayCpGraphCapture) path = kReplayCpGraphReplay;
        graph_id = shape;
    }
    void invalidate() {
        warmed = false;
        decode_graph_ready = false;
        cp_graph_ready = false;
        begin_step();
    }
    uint8_t step(int shape, bool cp) {
        begin_step();
        if (shape < 0) return path;
        if (cp) {
            if (!cp_graph_ready) note_cp_capture(shape);
            else note_cp_replay(shape);
            return path;
        }
        if (!warmed) {
            warmed = true;
            note_eager_warmup();
            return path;
        }
        if (!decode_graph_ready) note_decode_capture(shape);
        else note_decode_replay(shape);
        return path;
    }
};

/* ---------------- Per-step runtime ledger (opt-in) ---------------- */
struct StepLedger {
    uint64_t step_id = 0;
    uint64_t seq_id = 0;
    uint32_t slot_index = 0;
    uint8_t kind = 0; /* 0 decode, 1 prefill */
    bool route_observed = false;
    std::string draft_source = "unknown";
    uint32_t wire_draft_source = 0;
    uint32_t suffix_store_hits = 0;
    std::string native_sources_raw;
    uint32_t verify_count = 0;
    uint32_t verify_row_count = 0;
    uint32_t valid_rows = 0;
    uint32_t draft_accepted = 0;
    uint32_t draft_rejected = 0;
    uint32_t correction = 0;
    uint32_t bonus = 0;
    uint32_t emitted = 0;
    uint32_t rejected_count = 0;
    bool rollback = false;
    uint32_t journal_restore_count = 0;
    int graph_id = -1;
    std::string replay_path = "eager";
    std::string routing_fingerprint = "unobserved";
    std::string state_hash_before = "unobserved";
    std::string state_hash_after = "unobserved";
    bool timing_measured = false;
    double t_step_ms = 0.0;
    double t_plan_ms = 0.0, t_resolve_ms = 0.0, t_target_ms = 0.0, t_head_ms = 0.0,
           t_shared_verify_ms = 0.0, t_verify_ms = 0.0, t_rollback_ms = 0.0,
           t_commit_ms = 0.0, t_draft_ms = 0.0, t_finish_ms = 0.0, t_other_ms = 0.0;
    uint32_t cr = 0;
    KernelPath path;
};

// Host-wall timings for one forward_execute call. Step-level fields are shared
// by every per-slot record of the same step_id; slot_* fields accumulate the
// per-record slot phases so t_step_ms is never double-counted across slots.
struct StepTiming {
    bool measured = false;
    double step_ms = 0.0, plan_ms = 0.0, resolve_ms = 0.0, target_ms = 0.0, head_ms = 0.0,
           shared_verify_ms = 0.0, draft_ms = 0.0, finish_ms = 0.0;
    double slot_verify_ms = 0.0, slot_rollback_ms = 0.0, slot_commit_ms = 0.0;
};

inline void finalize_timings(const StepTiming &t, std::vector<StepLedger> &records) {
    if (!t.measured || records.empty()) return;
    const double attributed = t.plan_ms + t.resolve_ms + t.target_ms + t.head_ms +
                              t.shared_verify_ms + t.draft_ms + t.finish_ms +
                              t.slot_verify_ms + t.slot_rollback_ms + t.slot_commit_ms;
    const double other = t.step_ms > attributed ? t.step_ms - attributed : 0.0;
    for (auto &r : records) {
        r.timing_measured = true;
        r.t_step_ms = t.step_ms;
        r.t_plan_ms = t.plan_ms;
        r.t_resolve_ms = t.resolve_ms;
        r.t_target_ms = t.target_ms;
        r.t_head_ms = t.head_ms;
        r.t_shared_verify_ms = t.shared_verify_ms;
        r.t_draft_ms = t.draft_ms;
        r.t_finish_ms = t.finish_ms;
        r.t_other_ms = other;
    }
}

struct StepAccounting {
    uint32_t draft_accepted = 0;
    uint32_t draft_rejected = 0;
    uint32_t correction = 0;
    uint32_t bonus = 0;
    uint32_t emitted = 0;
    uint32_t valid_rows = 0;
    uint32_t rejected_count = 0;
    bool rollback = false;
    uint32_t journal_restore_count = 0;
};

inline StepAccounting account_verify(uint32_t verify_rows, const uint32_t *emitted,
                                     uint32_t emitted_count, const uint32_t *drafts,
                                     const uint8_t *accept_flags, uint32_t accept_count,
                                     uint32_t eos_token_id) {
    StepAccounting a;
    const uint32_t drafts_n = verify_rows > 1 ? verify_rows - 1 : 0;
    const bool flags_ok = accept_flags && emitted_count > 0 && accept_count >= emitted_count;
    for (uint32_t r = 0; r < emitted_count && r < verify_rows; ++r) {
        if (r < drafts_n) {
            const bool acc = flags_ok ? accept_flags[r] != 0 : emitted[r] == drafts[r];
            if (acc) ++a.draft_accepted;
            else ++a.correction;
        } else if (r == drafts_n) {
            ++a.bonus;
        }
        ++a.emitted;
        if (eos_token_id && emitted[r] == eos_token_id) break;
    }
    a.draft_rejected = drafts_n - a.draft_accepted;
    a.valid_rows = std::min(verify_rows, std::max(1u, a.emitted));
    a.rejected_count = verify_rows - a.valid_rows;
    a.rollback = a.rejected_count > 0;
    a.journal_restore_count = a.rollback ? journal_restore_count(a.rejected_count) : 0u;
    return a;
}

inline bool accounting_valid(const StepLedger &r) {
    if (r.emitted == 0) return false;
    if (r.emitted != r.draft_accepted + r.correction + r.bonus) return false;
    if (r.verify_count != r.verify_row_count) return false;
    if (r.verify_row_count == 0) return false;
    if (r.draft_accepted + r.draft_rejected != r.verify_row_count - 1u) return false;
    if (r.rejected_count != r.verify_row_count - r.valid_rows) return false;
    if (r.rejected_count < r.draft_rejected) return false;
    if (r.rollback != (r.rejected_count > 0)) return false;
    const uint32_t want_journal = r.rollback ? journal_restore_count(r.rejected_count) : 0u;
    if (r.journal_restore_count != want_journal) return false;
    if (r.kind == 1 && !(r.verify_row_count == 1 && r.valid_rows == 1 && r.emitted == 1 &&
                         r.draft_accepted == 0 && r.correction == 0 && r.bonus == 1))
        return false;
    return true;
}

inline std::string format_step_jsonl(const StepLedger &r) {
    std::string s;
    s.reserve(1024);
    s += "{\"record_type\":\"runtime_step_ledger\"";
    s += ",\"step_id\":" + std::to_string(r.step_id);
    s += ",\"seq_id\":" + std::to_string(r.seq_id);
    s += ",\"slot_index\":" + std::to_string(r.slot_index);
    s += ",\"kind\":" + std::to_string(r.kind);
    s += ",\"route_observed\":" + std::string(r.route_observed ? "true" : "false");
    s += ",\"draft_source\":\"" + r.draft_source + "\"";
    s += ",\"wire_draft_source\":" + std::to_string(r.wire_draft_source);
    s += ",\"suffix_store_hits\":" + std::to_string(r.suffix_store_hits);
    s += ",\"native_sources_raw\":\"" + json_escape(r.native_sources_raw) + "\"";
    s += ",\"verify_count\":" + std::to_string(r.verify_count);
    s += ",\"verify_row_count\":" + std::to_string(r.verify_row_count);
    s += ",\"valid_rows\":" + std::to_string(r.valid_rows);
    s += ",\"draft_accepted\":" + std::to_string(r.draft_accepted);
    s += ",\"draft_rejected\":" + std::to_string(r.draft_rejected);
    s += ",\"correction\":" + std::to_string(r.correction);
    s += ",\"bonus\":" + std::to_string(r.bonus);
    s += ",\"emitted\":" + std::to_string(r.emitted);
    s += ",\"rejected_count\":" + std::to_string(r.rejected_count);
    s += ",\"rollback\":" + std::string(r.rollback ? "true" : "false");
    s += ",\"journal_restore_count\":" + std::to_string(r.journal_restore_count);
    s += ",\"graph_id\":" + std::to_string(r.graph_id);
    s += ",\"replay_path\":\"" + json_escape(r.replay_path) + "\"";
    s += ",\"routing_fingerprint\":\"" + json_escape(r.routing_fingerprint) + "\"";
    s += ",\"state_hash_before\":\"" + json_escape(r.state_hash_before) + "\"";
    s += ",\"state_hash_after\":\"" + json_escape(r.state_hash_after) + "\"";
    s += ",\"timing_measured\":" + std::string(r.timing_measured ? "true" : "false");
    s += ",\"timing_clock\":\"" + std::string(r.timing_measured ? "host_steady_clock" : "none") + "\"";
    s += ",\"timing_boundary\":\"" +
         std::string(r.timing_measured ? "host_wall_only_no_gpu_timestamps" : "unmeasured") + "\"";
    s += ",\"timing_scope\":\"" +
         std::string(r.timing_measured ? "step_shared+slot_phases" : "unmeasured") + "\"";
    s += ",\"timing_window\":\"" +
         std::string(r.timing_measured ? "forward_execute" : "unmeasured") + "\"";
    s += ",\"timing_excludes\":\"" +
         std::string(r.timing_measured ? "step_plan_build,broadcast,snapshot_publish" : "unmeasured") + "\"";
    auto ms = [&](const char *name, double v) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%.4f", v);
        s += ",\"";
        s += name;
        s += "\":";
        s += buf;
    };
    ms("t_step_ms", r.t_step_ms);
    ms("t_plan_ms", r.t_plan_ms);
    ms("t_resolve_ms", r.t_resolve_ms);
    ms("t_target_ms", r.t_target_ms);
    ms("t_head_ms", r.t_head_ms);
    ms("t_shared_verify_ms", r.t_shared_verify_ms);
    ms("t_verify_ms", r.t_verify_ms);
    ms("t_rollback_ms", r.t_rollback_ms);
    ms("t_commit_ms", r.t_commit_ms);
    ms("t_draft_ms", r.t_draft_ms);
    ms("t_finish_ms", r.t_finish_ms);
    ms("t_other_ms", r.t_other_ms);
    s += ",\"cr\":" + std::to_string(r.cr);
    s += ",\"graph_shape\":" + std::to_string(r.path.graph_shape);
    s += ",\"cliffs\":" + std::to_string(r.path.cliffs);
    s += ",\"accounting_valid\":" + std::string(accounting_valid(r) ? "true" : "false");
    s += ",\"kernel_path_observed\":false";
    s += ",\"kernel_path_static\":{\"dense_bf16\":\"" + r.path.dense_bf16 +
         "\",\"dense_f8\":\"" + r.path.dense_f8 +
         "\",\"engram\":\"" + r.path.engram +
         "\",\"wo_a\":\"" + r.path.wo_a +
         "\",\"moe\":\"" + r.path.moe +
         "\",\"attention\":\"" + r.path.attention + "\"}}";
    return s;
}

} // namespace ledger
} // namespace hmrt
