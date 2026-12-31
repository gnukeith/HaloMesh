// Host-only tests for decode_ledger.hpp. Build from the repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I kernels/runtime/src
//       kernels/runtime/tests/test_decode_ledger.cpp -o <private>/test_decode_ledger
#include "decode_ledger.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace hmrt::ledger;

static int failures = 0;
#define CHECK(x)                                                                                 \
    do {                                                                                         \
        if (!(x)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                    \
            ++failures;                                                                          \
        }                                                                                        \
    } while (0)

static const char *env_get(const char *name) {
    static const char *const opts[][2] = {
        {"HALOMESH_HIP_GRAPHS", "0"},      {"HALOMESH_TIER1_FUSIONS", "1"},
        {"HALOMESH_CP_GRAPH", nullptr},    {"HALOMESH_V16_PAIR_QKV", "1"},
        {"HALOMESH_YOCO_SKIP", "1"},       {"HALOMESH_KV_UNPACK_REUSE", "1"},
        {"HALOMESH_GPU_SPIN_SYNC", "1"},   {"HALOMESH_RDMA_ZEROCOPY", "1"},
        {"HALOMESH_BATCH_SPEC_ADAPTIVE", "1"},
        {"HALOMESH_MOE_GROUPED_MIN_M", "65"},
        {"HALOMESH_DSPINE2_K", "8"},       {"HALOMESH_DSPINE2_MIN_CUM_PROB", "0.30"},
        {"HALOMESH_SPEC_MAX_ACTIVE", "3"}, {"HALOMESH_SPEC_MULTI_K", "4"},
        {"HALOMESH_SUFFIX_MAX_K", "512"},  {"HALOMESH_SUFFIX_MIN_MATCH", "4"},
        {"HALOMESH_PREFILL_PINGPONG", "1"},
    };
    for (const auto &o : opts)
        if (std::strcmp(o[0], name) == 0) return o[1];
    return nullptr;
}

static const char *bad_env(const char *name) {
    if (std::strcmp(name, "HALOMESH_HIP_GRAPHS") == 0) return "2";
    if (std::strcmp(name, "HALOMESH_TIER1_FUSIONS") == 0) return "1";
    if (std::strcmp(name, "HALOMESH_CP_GRAPH") == 0) return "1";
    return nullptr;
}

static ModeSelectors installed_selectors() {
    ModeSelectors m;
    CHECK(apply_env(m, env_get));
    return m;
}

static StepInputs solo(uint32_t rows, uint32_t p0, uint32_t cr, bool fp8_dense = true) {
    StepInputs in;
    in.rows = rows;
    in.original = rows;
    in.p0 = p0;
    in.heads = 24;
    in.cr = cr;
    in.fp8_dense = fp8_dense;
    in.fp8_wo_a = true;
    in.u2_experts = true;
    in.spec_verify = rows > 1;
    return in;
}

static void test_env() {
    ModeSelectors m = installed_selectors();
    CHECK(m.hip_graphs == false);
    CHECK(m.tier1_fusions == true);
    CHECK(m.cp_graph == false);
    CHECK(m.pair_qkv == true);
    CHECK(m.suffix_limit == 512);
    CHECK(m.suffix_min == 4);
    CHECK(m.dspine2_k == 8);
    CHECK(m.dspine2_min_cum_prob == 0.30f);
    CHECK(m.spec_max_active == 3);
    CHECK(m.spec_multi_k == 4);
    CHECK(m.grouped_min == 65);
    ModeSelectors bad;
    CHECK(!apply_env(bad, bad_env));
}

static void test_launch_and_shapes() {
    CHECK(projection_launch(1, 1, false) == 1);
    CHECK(projection_launch(9, 9, false) == 9);
    CHECK(projection_launch(8, 100, false) == 17);
    CHECK(projection_launch(8, 100, true) == 65);
    CHECK(projection_launch(20, 100, false) == 20);
    CHECK(gemm_cols(9, 25600) == 16);
    CHECK(gemm_cols(64, 1024) == 16);
    CHECK(decode_shape(1, 0) == 0);
    CHECK(decode_shape(6, 0) == 1);
    CHECK(decode_shape(8, 0) == 2);
    CHECK(decode_shape(12, 0) == 3);
    CHECK(decode_shape(16, 0) == 4);
    CHECK(decode_shape(9, 0) == -1);
    CHECK(decode_shape(16, 496) == 4);
    CHECK(decode_shape(16, 497) == -1);
    CHECK(attention_keys(1, 24) == 32);
    CHECK(attention_keys(15, 24) == 32);
    CHECK(attention_keys(16, 24) == 16);
    CHECK(attention_keys(1, 15) == 0);
}

static void test_solo_paths() {
    ModeSelectors inst = installed_selectors();

    // Drafting off: one row, eager installed config.
    KernelPath off = classify(solo(1, 100, 0), inst);
    CHECK(off.dense_bf16 == "gemv");
    CHECK(off.dense_f8 == "gemv");
    CHECK(off.engram == "fp8_gemv");
    CHECK(off.wo_a == "grouped_gemv");
    CHECK(off.moe == "persistent_fast_route");
    CHECK(off.attention == "decode_kv_prep_m1+attention_heads<32>");
    CHECK(off.graph_shape == -1);
    CHECK(off.cliffs == 0);

    // Learned DSpine2 b8: V=9.
    KernelPath learned = classify(solo(9, 100, 0), inst);
    CHECK(learned.dense_bf16 == "dense_rows");
    CHECK(learned.dense_f8 == "wmma_gemm");
    CHECK(learned.engram == "fp8_wmma_gemm");
    CHECK(learned.wo_a == "grouped_fp8_rows");
    CHECK(learned.moe == "dedup_schedule");
    CHECK(learned.attention == "shared_bank+attention_heads<32>");
    CHECK(learned.graph_shape == -1);
    CHECK((learned.cliffs & (kCliffEngramM | kCliffF8LinearM)) ==
          (kCliffEngramM | kCliffF8LinearM));
    CHECK((learned.cliffs & (kCliffBf16Gt16 | kCliffMoeGt16 | kCliffMoeGrouped |
                             kCliffAttentionPrefill | kCliffPairedQkvOff)) == 0);

    // Graph-eligible rows only {1,6,8,12,16} and p0+rows<=512.
    ModeSelectors graphs = inst;
    graphs.hip_graphs = true;
    KernelPath g6 = classify(solo(6, 100, 0), graphs);
    CHECK(g6.graph_shape == 1);
    CHECK(g6.cliffs & kCliffGraphEligible);
    CHECK(classify(solo(6, 507, 0), graphs).graph_shape == -1);
    CHECK(classify(solo(6, 506, 0), graphs).graph_shape == 1);
    CHECK(classify(solo(9, 100, 0), graphs).graph_shape == -1);
    CHECK(classify(solo(1, 512, 0), graphs).graph_shape == -1);
    CHECK(classify(solo(1, 511, 0), graphs).graph_shape == 0);

    // V=16 switches the attention_heads template key width.
    KernelPath v16 = classify(solo(16, 100, 0), inst);
    CHECK(v16.attention == "shared_bank+attention_heads<16>");
    CHECK(v16.cliffs & kCliffAttentionKeys16);

    // V=17: BF16/MoE/paired-QKV cliffs; attention prefill depends on width.
    KernelPath v17_long = classify(solo(17, 500, 1), inst);
    CHECK(v17_long.dense_bf16 == "prefill_wmma");
    CHECK(v17_long.moe == "dedup");
    CHECK(v17_long.wo_a == "grouped_fp8_tile");
    CHECK(v17_long.attention == "attention_prefill");
    CHECK(v17_long.cliffs & kCliffBf16Gt16);
    CHECK(v17_long.cliffs & kCliffMoeGt16);
    CHECK(v17_long.cliffs & kCliffPairedQkvOff);
    CHECK(v17_long.cliffs & kCliffAttentionPrefill);

    KernelPath v17_short = classify(solo(17, 0, 0), inst);
    CHECK(v17_short.attention == "shared_bank+attention_heads<16>");
    CHECK(!(v17_short.cliffs & kCliffAttentionPrefill));

    // Attention prefill boundary at width 256 for cr=1 and cr=2, never cr=0.
    CHECK(classify(solo(17, 110, 1), inst).attention == "shared_bank+attention_heads<16>");
    CHECK(classify(solo(17, 111, 1), inst).attention == "attention_prefill");
    CHECK(classify(solo(17, 238, 2), inst).attention == "shared_bank+attention_heads<16>");
    CHECK(classify(solo(17, 239, 2), inst).attention == "attention_prefill");
    CHECK(classify(solo(17, 4000, 0), inst).attention == "shared_bank+attention_heads<16>");

    // V=65 crosses MoE grouped_prefill and wo_a WMMA.
    KernelPath v65 = classify(solo(65, 1000, 2), inst);
    CHECK(v65.moe == "grouped_prefill");
    CHECK(v65.wo_a == "grouped_gemm");
    CHECK(v65.cliffs & kCliffMoeGrouped);
    CHECK(v65.attention == "attention_prefill");

    // Tier-1 off: V=1 uses plain persistent, V=9 uses non-fused dedup.
    ModeSelectors plain = inst;
    plain.tier1_fusions = false;
    CHECK(classify(solo(1, 100, 0), plain).moe == "persistent_fast");
    CHECK(classify(solo(9, 100, 0), plain).moe == "dedup");
    CHECK(classify(solo(1, 100, 0), plain).attention == "attention_kv_build+attention_heads<32>");

    // journal_restore_count clamp recorded, including V=513.
    DraftObservation suffix_obs;
    suffix_obs.observed = true;
    suffix_obs.native_mask = kNativeSuffixStore;
    suffix_obs.suffix_store_hits = 1;
    suffix_obs.raw = "HM_DRAFT_SOURCE_SUFFIX=1";
    StepRecord r = record_step(solo(513, 1000, 2), inst, 7, suffix_obs, 100, 513);
    CHECK(r.verify_count == 513);
    CHECK(r.rejected_count == 413);
    CHECK(r.journal_restore == 128);
    CHECK(r.path.cliffs & kCliffJournalClamp);
    CHECK(r.route_observed);
    CHECK(r.draft_source == "suffix_store");
    CHECK(r.suffix_store_hits == 1);
    StepRecord r2 = record_step(solo(513, 1000, 2), inst, 8, suffix_obs, 400, 513);
    CHECK(r2.rejected_count == 113);
    CHECK(r2.journal_restore == 113);
    CHECK(!(r2.path.cliffs & kCliffJournalClamp));
    DraftObservation none_obs;
    none_obs.observed = true;
    StepRecord r3 = record_step(solo(9, 100, 0), inst, 9, none_obs, 9, 9);
    CHECK(r3.rejected_count == 0);
    CHECK(r3.journal_restore == 0);
    CHECK(r3.draft_source == "none");
    CHECK(r3.suffix_store_hits == 0);

    // Schema rev 03:36Z draft_source labels; gateway hits only in suffix_store_hits.
    DraftObservation templ;
    templ.observed = true;
    templ.native_mask = kNativeTemplate;
    StepRecord rt = record_step(solo(9, 100, 0), inst, 10, templ, 9, 9);
    CHECK(rt.draft_source == "template");
    CHECK(rt.suffix_store_hits == 0);
    CHECK(rt.native_sources_raw == "HM_DRAFT_SOURCE_TEMPLATE=2");
    DraftObservation ngram;
    ngram.observed = true;
    ngram.native_mask = kNativeNgram;
    StepRecord rn = record_step(solo(9, 100, 0), inst, 11, ngram, 9, 9);
    CHECK(rn.draft_source == "native_ngram");
    CHECK(rn.suffix_store_hits == 0);
    DraftObservation learned_obs;
    learned_obs.observed = true;
    learned_obs.native_mask = kNativeLearned;
    StepRecord rl = record_step(solo(9, 100, 0), inst, 12, learned_obs, 9, 9);
    CHECK(rl.draft_source == "learned");
    CHECK(rl.suffix_store_hits == 0);
    DraftObservation mixed_tl;
    mixed_tl.observed = true;
    mixed_tl.native_mask = kNativeTemplate | kNativeLearned;
    StepRecord rmtl = record_step(solo(9, 100, 0), inst, 13, mixed_tl, 9, 9);
    CHECK(rmtl.draft_source == "mixed");
    CHECK(rmtl.suffix_store_hits == 0);
    CHECK(rmtl.native_sources_raw.find("HM_DRAFT_SOURCE_TEMPLATE=2") != std::string::npos);
    CHECK(rmtl.native_sources_raw.find("learned") != std::string::npos);
    DraftObservation mixed_sn;
    mixed_sn.observed = true;
    mixed_sn.native_mask = kNativeSuffixStore | kNativeNgram;
    mixed_sn.suffix_store_hits = 1;
    StepRecord rmsn = record_step(solo(9, 100, 0), inst, 14, mixed_sn, 9, 9);
    CHECK(rmsn.draft_source == "mixed");
    CHECK(rmsn.suffix_store_hits == 1);
    CHECK(rmsn.native_sources_raw.find("HM_DRAFT_SOURCE_SUFFIX=1") != std::string::npos);
    CHECK(rmsn.native_sources_raw.find("native_ngram") != std::string::npos);

    // Unobserved route is unknown with null counts; never inferred from seed=0.
    DraftObservation unobserved;
    StepRecord ru = record_step(solo(9, 100, 0), inst, 15, unobserved, 9, 9);
    CHECK(!ru.route_observed);
    CHECK(ru.draft_source == "unknown");
    std::string unknown_line = format_jsonl(ru);
    CHECK(unknown_line.find("\"route_observed\":false") != std::string::npos);
    CHECK(unknown_line.find("\"draft_source\":\"unknown\"") != std::string::npos);
    CHECK(unknown_line.find("\"suffix_store_hits\":null") != std::string::npos);
    CHECK(unknown_line.find("\"native_sources_raw\":null") != std::string::npos);

    std::string line = format_jsonl(r);
    CHECK(line.find("\"route_observed\":true") != std::string::npos);
    CHECK(line.find("\"draft_source\":\"suffix_store\"") != std::string::npos);
    CHECK(line.find("\"suffix_store_hits\":1") != std::string::npos);
    CHECK(line.find("\"native_sources_raw\":\"HM_DRAFT_SOURCE_SUFFIX=1\"") != std::string::npos);
    CHECK(line.find("\"verify_row_count\":513") != std::string::npos);
    CHECK(line.find("\"journal_restore_count\":128") != std::string::npos);
    CHECK(line.find("\"kernel_path_observed\":false") != std::string::npos);
    CHECK(line.find("\"kernel_path_static\":{") != std::string::npos);
    CHECK(line.find("\"kernel_path\":") == std::string::npos);
    CHECK(line.find("\"moe\":\"grouped_prefill\"") != std::string::npos);
    CHECK(line.find('\n') == std::string::npos);

}

// Exact model of k_window_temp save + k_window_restore_span vs serial ring.
struct RingModel {
    static constexpr uint32_t W = 128;
    struct Val {
        int kind = 0; // 0 zero, 1 old pre-step, 2 new row
        int id = -1;
        bool operator==(const Val &o) const { return kind == o.kind && id == o.id; }
    };
    static std::vector<Val> old_ring(uint32_t p0) {
        std::vector<Val> r(W);
        for (uint32_t pos = p0 > W ? p0 - W : 0; pos < p0; ++pos)
            r[pos % W] = {1, int(pos)};
        return r;
    }
    static std::vector<Val> serial(uint32_t p0, uint32_t valid) {
        auto r = old_ring(p0);
        for (uint32_t i = 0; i < valid; ++i) r[(p0 + i) % W] = {2, int(i)};
        return r;
    }
    static std::vector<Val> rollback(uint32_t p0, uint32_t V, uint32_t valid) {
        auto ring = old_ring(p0);
        std::vector<Val> cur(V);
        for (uint32_t r = 0; r < V; ++r) cur[r] = {2, int(r)};
        std::vector<Val> saved(V);
        for (uint32_t r = 0; r < V; ++r) {
            uint32_t pos = p0 + r, slot = pos % W;
            if (pos < W) saved[r] = {0, -1};
            else if (r < W) saved[r] = ring[slot];
            else saved[r] = cur[r - W];
            ring[slot] = cur[r];
        }
        uint32_t rejected = V - valid;
        uint32_t n = rejected < W ? rejected : W;
        for (uint32_t j = 0; j < n; ++j) {
            uint32_t r = valid + j;
            ring[(p0 + r) % W] = saved[r];
        }
        return ring;
    }
};

static void test_ring_journal() {
    const uint32_t vs[] = {1, 8, 9, 16, 17, 64, 65, 127, 128, 129, 200, 300, 513};
    const uint32_t p0s[] = {0, 1, 2, 64, 127, 128, 129, 200, 1000, 100000};
    int cases = 0;
    for (uint32_t p0 : p0s)
        for (uint32_t V : vs) {
            std::vector<uint32_t> valids = {1, V > 1 ? V - 1 : 1};
            for (uint32_t extra : {50u, 128u, 150u})
                if (extra < V) valids.push_back(extra);
            for (uint32_t valid : valids) {
                if (valid < 1 || valid >= V) continue;
                ++cases;
                CHECK(RingModel::rollback(p0, V, valid) == RingModel::serial(p0, valid));
                CHECK(valid <= kSpecMaxRows);
            }
        }
    CHECK(cases > 300);
    std::printf("ring journal cases: %d\n", cases);
}

// Exact model of k_compress_step batched replay vs serial single-row calls.
struct CompressModel {
    static constexpr uint32_t D = 4; // symbolic kKVDim
    struct Result {
        std::vector<int> pairs; // flattened emitted pairs, each 2*D entries
        std::vector<int> state; // 2*D half-slot entries
        bool operator==(const Result &o) const { return pairs == o.pairs && state == o.state; }
    };
    static void step(const std::vector<int> &kv, uint32_t rows, uint32_t start_pos,
                     std::vector<int> &state, std::vector<int> &pairs) {
        if (rows == 0) return;
        uint32_t n_pairs = (rows + (start_pos & 1u)) / 2;
        uint32_t blocks = n_pairs ? n_pairs : 1;
        for (uint32_t g = 0; g < blocks; ++g) {
            uint32_t end = 2 * g + 1 - (start_pos & 1u);
            if (end < rows) {
                uint32_t to = 2 * g * D;
                uint32_t from = end * D;
                if (pairs.size() < to + 2 * D) pairs.resize(to + 2 * D, 0);
                for (uint32_t d = 0; d < D; ++d) {
                    pairs[to + d] = end ? kv[from - D + d] + 1 : state[d] + 1;
                    pairs[to + D + d] = kv[from + d] + 1;
                }
            }
            if (g == 0) {
                for (uint32_t r = rows > 1 ? rows - 2 : 0; r < rows; ++r) {
                    uint32_t slot = ((start_pos + r) & 1u) * D;
                    for (uint32_t d = 0; d < D; ++d) state[slot + d] = kv[r * D + d];
                }
            }
        }
    }
    static Result batched(uint32_t p0, uint32_t rows) {
        std::vector<int> kv(rows * D);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t d = 0; d < D; ++d) kv[r * D + d] = int(r);
        Result out;
        out.state.assign(2 * D, -1000);
        for (uint32_t d = 0; d < D; ++d) out.state[d] = -1 - int(d);
        step(kv, rows, p0, out.state, out.pairs);
        return out;
    }
    static Result serial(uint32_t p0, uint32_t rows) {
        Result out;
        out.state.assign(2 * D, -1000);
        for (uint32_t d = 0; d < D; ++d) out.state[d] = -1 - int(d);
        for (uint32_t i = 0; i < rows; ++i) {
            std::vector<int> kv(D);
            for (uint32_t d = 0; d < D; ++d) kv[d] = int(i);
            std::vector<int> step_pairs;
            step(kv, 1, p0 + i, out.state, step_pairs);
            for (int v : step_pairs) out.pairs.push_back(v);
        }
        return out;
    }
};

static void test_compression_replay() {
    for (uint32_t p0 : {0u, 1u, 2u, 127u, 128u, 129u})
        for (uint32_t rows : {1u, 2u, 3u, 8u, 9u, 50u, 128u, 150u, 513u}) {
            auto b = CompressModel::batched(p0, rows);
            auto s = CompressModel::serial(p0, rows);
            CHECK(b.pairs == s.pairs);
            CHECK(b.state == s.state);
        }
}

static void test_selector_parse_and_derive() {
    DraftMode m = DraftMode::Legacy;
    CHECK(parse_draft_mode(nullptr, m) && m == DraftMode::Legacy);
    CHECK(parse_draft_mode("legacy", m) && m == DraftMode::Legacy);
    CHECK(parse_draft_mode("off", m) && m == DraftMode::Off);
    CHECK(parse_draft_mode("suffix_only", m) && m == DraftMode::SuffixOnly);
    CHECK(parse_draft_mode("suffix", m) && m == DraftMode::SuffixOnly);
    CHECK(parse_draft_mode("learned_dspine2_only", m) && m == DraftMode::LearnedDspine2Only);
    CHECK(parse_draft_mode("learned", m) && m == DraftMode::LearnedDspine2Only);
    CHECK(parse_draft_mode("hybrid", m) && m == DraftMode::Hybrid);
    CHECK(!parse_draft_mode("", m));
    CHECK(!parse_draft_mode("OFF", m));
    CHECK(!parse_draft_mode("suffix-only", m));
    CHECK(!parse_draft_mode("bogus", m));
    CHECK(std::strcmp(draft_mode_name(DraftMode::Off), "off") == 0);
    CHECK(std::strcmp(draft_mode_name(DraftMode::SuffixOnly), "suffix_only") == 0);
    CHECK(std::strcmp(draft_mode_name(DraftMode::LearnedDspine2Only), "learned_dspine2_only") == 0);

    uint32_t src = 0;
    CHECK(parse_draft_suffix_sources(nullptr, src) && src == kSuffixSourcesAll);
    CHECK(parse_draft_suffix_sources("", src) && src == kSuffixSourcesAll);
    CHECK(parse_draft_suffix_sources("template", src) && src == kSuffixSourceTemplate);
    CHECK(parse_draft_suffix_sources("suffix_store", src) && src == kSuffixSourceStore);
    CHECK(parse_draft_suffix_sources("native_ngram", src) && src == kSuffixSourceNgram);
    CHECK(parse_draft_suffix_sources("template,suffix_store,native_ngram", src) &&
          src == kSuffixSourcesAll);
    CHECK(parse_draft_suffix_sources("native_ngram,template", src) &&
          src == (kSuffixSourceNgram | kSuffixSourceTemplate));
    CHECK(!parse_draft_suffix_sources("template,", src));
    CHECK(!parse_draft_suffix_sources(",template", src));
    CHECK(!parse_draft_suffix_sources("template,template", src));
    CHECK(!parse_draft_suffix_sources("bogus", src));
    CHECK(!parse_draft_suffix_sources("TEMPLATE", src));

    auto p = derive_draft_policy(nullptr, nullptr);
    CHECK(p.valid && p.mode == DraftMode::Legacy && p.suffix_sources == kSuffixSourcesAll);
    p = derive_draft_policy("off", nullptr);
    CHECK(p.valid && p.mode == DraftMode::Off && p.suffix_sources == kSuffixSourcesAll);
    p = derive_draft_policy("off", "template");
    CHECK(!p.valid);
    p = derive_draft_policy("learned", "suffix_store");
    CHECK(!p.valid);
    p = derive_draft_policy("legacy", "template");
    CHECK(!p.valid);
    p = derive_draft_policy("suffix_only", nullptr);
    CHECK(p.valid && p.suffix_sources == kSuffixSourcesAll);
    p = derive_draft_policy("suffix_only", "");
    CHECK(p.valid && p.suffix_sources == kSuffixSourcesAll);
    p = derive_draft_policy("suffix_only", "suffix_store");
    CHECK(p.valid && p.suffix_sources == kSuffixSourceStore);
    p = derive_draft_policy("hybrid", "template,native_ngram");
    CHECK(p.valid && p.mode == DraftMode::Hybrid &&
          p.suffix_sources == (kSuffixSourceTemplate | kSuffixSourceNgram));
    p = derive_draft_policy("bogus", nullptr);
    CHECK(!p.valid);

    CHECK(draft_mode_allows_suffix(DraftMode::Legacy));
    CHECK(!draft_mode_allows_suffix(DraftMode::Off));
    CHECK(draft_mode_allows_suffix(DraftMode::SuffixOnly));
    CHECK(!draft_mode_allows_suffix(DraftMode::LearnedDspine2Only));
    CHECK(draft_mode_allows_suffix(DraftMode::Hybrid));
    CHECK(draft_mode_allows_learned(DraftMode::Legacy));
    CHECK(!draft_mode_allows_learned(DraftMode::Off));
    CHECK(!draft_mode_allows_learned(DraftMode::SuffixOnly));
    CHECK(draft_mode_allows_learned(DraftMode::LearnedDspine2Only));
    CHECK(draft_mode_allows_learned(DraftMode::Hybrid));

    CHECK(draft_seed_source_allowed(DraftMode::Legacy, 7, 1));
    CHECK(draft_seed_source_allowed(DraftMode::Legacy, 7, 2));
    CHECK(draft_seed_source_allowed(DraftMode::Legacy, 7, 3));
    CHECK(!draft_seed_source_allowed(DraftMode::Legacy, 7, 0));
    CHECK(!draft_seed_source_allowed(DraftMode::Legacy, 7, 4));
    CHECK(draft_seed_source_allowed(DraftMode::SuffixOnly, kSuffixSourceTemplate, 2));
    CHECK(!draft_seed_source_allowed(DraftMode::SuffixOnly, kSuffixSourceTemplate, 1));
    CHECK(draft_seed_source_allowed(DraftMode::SuffixOnly, kSuffixSourceStore, 1));
    CHECK(!draft_seed_source_allowed(DraftMode::SuffixOnly, kSuffixSourceStore, 2));
    CHECK(draft_seed_source_allowed(DraftMode::SuffixOnly, 7, 1));
    CHECK(draft_seed_source_allowed(DraftMode::SuffixOnly, 7, 2));
    CHECK(!draft_seed_source_allowed(DraftMode::SuffixOnly, 7, 3));
    CHECK(draft_seed_source_allowed(DraftMode::Hybrid, 7, 1));
    CHECK(draft_seed_source_allowed(DraftMode::Hybrid, 7, 2));
    CHECK(!draft_seed_source_allowed(DraftMode::Hybrid, 7, 3));
    CHECK(!draft_seed_source_allowed(DraftMode::Hybrid, kSuffixSourceNgram, 1));
    CHECK(!draft_seed_source_allowed(DraftMode::Hybrid, kSuffixSourceNgram, 2));
    CHECK(draft_seed_source_allowed(DraftMode::Hybrid, kSuffixSourceTemplate, 2));
    CHECK(!draft_seed_source_allowed(DraftMode::Hybrid, kSuffixSourceTemplate, 1));
    CHECK(draft_seed_source_allowed(DraftMode::Hybrid, kSuffixSourceStore, 1));
    CHECK(!draft_seed_source_allowed(DraftMode::Hybrid, kSuffixSourceStore, 2));
    CHECK(!draft_seed_source_allowed(DraftMode::Off, 7, 1));
    CHECK(!draft_seed_source_allowed(DraftMode::LearnedDspine2Only, 7, 1));
    CHECK(!draft_seed_source_allowed(DraftMode::LearnedDspine2Only, 7, 2));

    CHECK(origin_from_wire_source(2) == kOriginTemplate);
    CHECK(origin_from_wire_source(1) == kOriginSuffixStore);
    CHECK(origin_from_wire_source(3) == kOriginPool);
    CHECK(origin_from_wire_source(0) == 0);
    CHECK(std::strcmp(origin_label(false, 0), "unknown") == 0);
    CHECK(std::strcmp(origin_label(true, 0), "none") == 0);
    CHECK(std::strcmp(origin_label(true, kOriginTemplate), "template") == 0);
    CHECK(std::strcmp(origin_label(true, kOriginSuffixStore), "suffix_store") == 0);
    CHECK(std::strcmp(origin_label(true, kOriginNgram), "native_ngram") == 0);
    CHECK(std::strcmp(origin_label(true, kOriginLearned), "learned") == 0);
    CHECK(std::strcmp(origin_label(true, kOriginNgram | kOriginLearned), "mixed") == 0);
    CHECK(origin_sources_raw(kOriginNgram) == "native_ngram");
    CHECK(origin_sources_raw(kOriginSuffixStore) == "HM_DRAFT_SOURCE_SUFFIX=1");
    CHECK(origin_sources_raw(kOriginTemplate) == "HM_DRAFT_SOURCE_TEMPLATE=2");
    CHECK(origin_sources_raw(kOriginPool) == "HM_DRAFT_SOURCE_POOL=3");
    CHECK(draft_origin_allowed(DraftMode::Legacy, 7, kOriginPool));
    CHECK(!draft_origin_allowed(DraftMode::Off, 7, kOriginTemplate));
    CHECK(draft_origin_allowed(DraftMode::LearnedDspine2Only, 0, kOriginLearned));
    CHECK(!draft_origin_allowed(DraftMode::LearnedDspine2Only, 0, kOriginNgram));
    CHECK(draft_origin_allowed(DraftMode::SuffixOnly, kSuffixSourceTemplate, kOriginTemplate));
    CHECK(!draft_origin_allowed(DraftMode::SuffixOnly, kSuffixSourceTemplate, kOriginSuffixStore));
    CHECK(!draft_origin_allowed(DraftMode::SuffixOnly, kSuffixSourceTemplate, kOriginNgram));
    CHECK(!draft_origin_allowed(DraftMode::SuffixOnly, 7, kOriginLearned));
    CHECK(!draft_origin_allowed(DraftMode::SuffixOnly, 7, kOriginPool));
    CHECK(draft_origin_allowed(DraftMode::Hybrid, kSuffixSourceTemplate, kOriginTemplate));
    CHECK(draft_origin_allowed(DraftMode::Hybrid, kSuffixSourceTemplate, kOriginLearned));
    CHECK(!draft_origin_allowed(DraftMode::Hybrid, kSuffixSourceTemplate, kOriginSuffixStore));
    CHECK(!draft_origin_allowed(DraftMode::Hybrid, kSuffixSourceTemplate, kOriginNgram));
    CHECK(!draft_origin_allowed(DraftMode::Hybrid, 7, kOriginPool));
    CHECK(draft_origin_allowed(DraftMode::Hybrid, 7, kOriginNgram));
}

static StepLedger ledger_case(uint8_t kind, uint32_t V, uint32_t valid, uint32_t accepted,
                              uint32_t rejected, uint32_t correction, uint32_t bonus,
                              uint32_t emitted) {
    StepLedger r;
    r.kind = kind;
    r.verify_count = V;
    r.verify_row_count = V;
    r.valid_rows = valid;
    r.draft_accepted = accepted;
    r.draft_rejected = rejected;
    r.correction = correction;
    r.bonus = bonus;
    r.emitted = emitted;
    r.rejected_count = V - valid;
    r.rollback = r.rejected_count > 0;
    r.journal_restore_count = r.rollback ? journal_restore_count(r.rejected_count) : 0u;
    return r;
}

static void test_step_ledger_accounting() {
    CHECK(journal_restore_count(0) == 0);
    CHECK(journal_restore_count(1) == 1);
    CHECK(journal_restore_count(128) == 128);
    CHECK(journal_restore_count(129) == 128);
    CHECK(journal_restore_count(513) == 128);

    // All drafts accepted plus bonus row.
    auto r = ledger_case(0, 5, 5, 4, 0, 0, 1, 5);
    CHECK(accounting_valid(r));
    // Mismatch at row 2: accepted 2 drafts, correction token, rollback 2 rows.
    r = ledger_case(0, 5, 3, 2, 2, 1, 0, 3);
    CHECK(accounting_valid(r));
    // Accepted EOS at row 1: accepted 2, no bonus emitted, rejected includes bonus row.
    r = ledger_case(0, 5, 2, 2, 2, 0, 0, 2);
    CHECK(accounting_valid(r));
    CHECK(r.rejected_count == 3 && r.journal_restore_count == 3);
    // Output-budget truncation at V=5 emitting 2 accepted drafts.
    r = ledger_case(0, 5, 2, 2, 2, 0, 0, 2);
    CHECK(accounting_valid(r));
    // Sampled lossless residual correction whose token id equals the draft:
    // classification uses the accept flag, so accepted=0, correction=1.
    r = ledger_case(0, 4, 1, 0, 3, 1, 0, 1);
    CHECK(accounting_valid(r));
    // One-hot/sampled accept row 0 then residual correction row 1.
    r = ledger_case(0, 4, 2, 1, 2, 1, 0, 2);
    CHECK(accounting_valid(r));
    // EOS bonus at row V-1.
    r = ledger_case(0, 3, 3, 2, 0, 0, 1, 3);
    CHECK(accounting_valid(r));
    // V=1 decode bonus row and V=1 prefill bonus row.
    r = ledger_case(0, 1, 1, 0, 0, 0, 1, 1);
    CHECK(accounting_valid(r));
    r = ledger_case(1, 1, 1, 0, 0, 0, 1, 1);
    CHECK(accounting_valid(r));
    // Negative controls: each broken identity fails closed.
    r = ledger_case(0, 5, 5, 4, 0, 0, 1, 4);
    CHECK(!accounting_valid(r));
    r = ledger_case(0, 5, 3, 2, 2, 1, 0, 3);
    r.verify_count = 4;
    CHECK(!accounting_valid(r));
    r = ledger_case(0, 5, 3, 2, 2, 1, 0, 3);
    r.rollback = false;
    CHECK(!accounting_valid(r));
    r = ledger_case(0, 5, 3, 2, 2, 1, 0, 3);
    r.journal_restore_count = 0;
    CHECK(!accounting_valid(r));
    r = ledger_case(1, 2, 2, 1, 0, 0, 1, 2);
    CHECK(!accounting_valid(r));
    r = ledger_case(0, 5, 5, 0, 4, 0, 0, 0);
    CHECK(!accounting_valid(r));
    r = ledger_case(0, 1, 0, 0, 0, 0, 0, 0);
    CHECK(!accounting_valid(r));

    r = ledger_case(0, 5, 3, 2, 2, 1, 0, 3);
    r.step_id = 77;
    r.seq_id = 42;
    r.slot_index = 1;
    r.draft_source = "native_ngram";
    r.wire_draft_source = 1;
    r.suffix_store_hits = 0;
    r.native_sources_raw = origin_sources_raw(kOriginNgram);
    r.replay_path = "decode_graph";
    r.graph_id = 3;
    r.state_hash_before = "0123456789abcdef";
    r.state_hash_after = "fedcba9876543210";
    std::string line = format_step_jsonl(r);
    CHECK(line.find("\"record_type\":\"runtime_step_ledger\"") != std::string::npos);
    CHECK(line.find("\"step_id\":77") != std::string::npos);
    CHECK(line.find("\"draft_source\":\"native_ngram\"") != std::string::npos);
    CHECK(line.find("\"wire_draft_source\":1") != std::string::npos);
    CHECK(line.find("\"suffix_store_hits\":0") != std::string::npos);
    CHECK(line.find("\"native_sources_raw\":\"native_ngram\"") != std::string::npos);
    CHECK(line.find("\"graph_id\":3") != std::string::npos);
    CHECK(line.find("\"replay_path\":\"decode_graph\"") != std::string::npos);
    CHECK(line.find("\"accounting_valid\":true") != std::string::npos);
    CHECK(line.find("\"kernel_path_observed\":false") != std::string::npos);
    CHECK(line.find("\"timing_measured\":false") != std::string::npos);
    CHECK(line.find("\"timing_clock\":\"none\"") != std::string::npos);
    CHECK(line.find("\"timing_boundary\":\"unmeasured\"") != std::string::npos);
    CHECK(line.find("\"timing_window\":\"unmeasured\"") != std::string::npos);
    CHECK(line.find("\"timing_excludes\":\"unmeasured\"") != std::string::npos);
    r.timing_measured = true;
    r.t_step_ms = 12.5;
    r.t_plan_ms = 1.25;
    r.t_resolve_ms = 2.25;
    r.t_target_ms = 3.5;
    r.t_head_ms = 1.0;
    r.t_shared_verify_ms = 1.75;
    r.t_verify_ms = 2.0;
    r.t_rollback_ms = 0.5;
    r.t_commit_ms = 1.25;
    r.t_draft_ms = 1.5;
    r.t_finish_ms = 0.75;
    r.t_other_ms = 0.75;
    line = format_step_jsonl(r);
    CHECK(line.find("\"timing_measured\":true") != std::string::npos);
    CHECK(line.find("\"timing_clock\":\"host_steady_clock\"") != std::string::npos);
    CHECK(line.find("\"timing_boundary\":\"host_wall_only_no_gpu_timestamps\"") !=
          std::string::npos);
    CHECK(line.find("\"timing_scope\":\"step_shared+slot_phases\"") != std::string::npos);
    CHECK(line.find("\"timing_window\":\"forward_execute\"") != std::string::npos);
    CHECK(line.find("\"timing_excludes\":\"step_plan_build,broadcast,snapshot_publish\"") !=
          std::string::npos);
    CHECK(line.find("\"t_step_ms\":12.5000") != std::string::npos);
    CHECK(line.find("\"t_plan_ms\":1.2500") != std::string::npos);
    CHECK(line.find("\"t_resolve_ms\":2.2500") != std::string::npos);
    CHECK(line.find("\"t_target_ms\":3.5000") != std::string::npos);
    CHECK(line.find("\"t_head_ms\":1.0000") != std::string::npos);
    CHECK(line.find("\"t_shared_verify_ms\":1.7500") != std::string::npos);
    CHECK(line.find("\"t_verify_ms\":2.0000") != std::string::npos);
    CHECK(line.find("\"t_rollback_ms\":0.5000") != std::string::npos);
    CHECK(line.find("\"t_commit_ms\":1.2500") != std::string::npos);
    CHECK(line.find("\"t_draft_ms\":1.5000") != std::string::npos);
    CHECK(line.find("\"t_finish_ms\":0.7500") != std::string::npos);
    CHECK(line.find("\"t_other_ms\":0.7500") != std::string::npos);
    r.valid_rows = 4;
    line = format_step_jsonl(r);
    CHECK(line.find("\"accounting_valid\":false") != std::string::npos);
}

static void test_graph_path_and_timing() {
    CHECK(std::strcmp(replay_path_name(kReplayEager), "eager") == 0);
    CHECK(std::strcmp(replay_path_name(kReplayEagerWarmup), "eager_warmup") == 0);
    CHECK(std::strcmp(replay_path_name(kReplayDecodeGraphCapture), "decode_graph_capture") == 0);
    CHECK(std::strcmp(replay_path_name(kReplayDecodeGraphReplay), "decode_graph_replay") == 0);
    CHECK(std::strcmp(replay_path_name(kReplayCpGraphCapture), "cp_graph_capture") == 0);
    CHECK(std::strcmp(replay_path_name(kReplayCpGraphReplay), "cp_graph_replay") == 0);
    GraphPathState g;
    CHECK(g.step(0, false) == kReplayEagerWarmup && g.graph_id == -1);
    CHECK(g.step(0, false) == kReplayDecodeGraphCapture && g.graph_id == 0);
    CHECK(g.step(0, false) == kReplayDecodeGraphReplay && g.graph_id == 0);
    g.invalidate();
    CHECK(g.step(0, false) == kReplayEagerWarmup && g.graph_id == -1);
    CHECK(g.step(0, false) == kReplayDecodeGraphCapture && g.graph_id == 0);
    CHECK(g.step(0, false) == kReplayDecodeGraphReplay && g.graph_id == 0);
    GraphPathState cp;
    CHECK(cp.step(2, true) == kReplayCpGraphCapture && cp.graph_id == 2);
    CHECK(cp.step(2, true) == kReplayCpGraphReplay && cp.graph_id == 2);
    cp.invalidate();
    CHECK(cp.step(2, true) == kReplayCpGraphCapture && cp.graph_id == 2);
    CHECK(cp.step(-1, true) == kReplayEager && cp.graph_id == -1);

    StepTiming t;
    t.measured = true;
    t.step_ms = 20.0;
    t.plan_ms = 1.0;
    t.resolve_ms = 2.0;
    t.target_ms = 2.0;
    t.head_ms = 1.0;
    t.shared_verify_ms = 3.0;
    t.draft_ms = 1.5;
    t.finish_ms = 1.5;
    t.slot_verify_ms = 4.0;
    t.slot_rollback_ms = 1.0;
    t.slot_commit_ms = 2.0;
    std::vector<StepLedger> recs(2);
    recs[0].t_verify_ms = 2.5;
    recs[0].t_rollback_ms = 1.0;
    recs[0].t_commit_ms = 1.25;
    recs[1].t_verify_ms = 1.5;
    recs[1].t_rollback_ms = 0.0;
    recs[1].t_commit_ms = 0.75;
    finalize_timings(t, recs);
    const double attributed = t.plan_ms + t.resolve_ms + t.target_ms + t.head_ms +
                              t.shared_verify_ms + t.draft_ms + t.finish_ms +
                              t.slot_verify_ms + t.slot_rollback_ms + t.slot_commit_ms;
    CHECK(attributed == 19.0);
    CHECK(recs[0].timing_measured && recs[1].timing_measured);
    CHECK(recs[0].t_step_ms == 20.0 && recs[1].t_step_ms == 20.0);
    CHECK(recs[0].t_plan_ms == 1.0 && recs[1].t_plan_ms == 1.0);
    CHECK(recs[0].t_resolve_ms == 2.0 && recs[1].t_resolve_ms == 2.0);
    CHECK(recs[0].t_target_ms == 2.0 && recs[1].t_target_ms == 2.0);
    CHECK(recs[0].t_head_ms == 1.0 && recs[1].t_head_ms == 1.0);
    CHECK(recs[0].t_shared_verify_ms == 3.0 && recs[1].t_shared_verify_ms == 3.0);
    CHECK(recs[0].t_draft_ms == 1.5 && recs[1].t_finish_ms == 1.5);
    CHECK(recs[0].t_verify_ms == 2.5 && recs[1].t_verify_ms == 1.5);
    CHECK(recs[0].t_rollback_ms == 1.0 && recs[1].t_rollback_ms == 0.0);
    CHECK(recs[0].t_commit_ms == 1.25 && recs[1].t_commit_ms == 0.75);
    CHECK(recs[0].t_other_ms == 1.0 && recs[1].t_other_ms == 1.0);
    CHECK(recs[0].t_step_ms == attributed + recs[0].t_other_ms);
    CHECK(recs[1].t_step_ms == attributed + recs[1].t_other_ms);
    StepTiming over;
    over.measured = true;
    over.step_ms = 1.0;
    over.resolve_ms = 2.0;
    std::vector<StepLedger> over_recs(1);
    finalize_timings(over, over_recs);
    CHECK(over_recs[0].t_other_ms == 0.0 && over_recs[0].t_resolve_ms == 2.0);
    StepTiming un;
    std::vector<StepLedger> none(1);
    finalize_timings(un, none);
    CHECK(!none[0].timing_measured && none[0].t_step_ms == 0.0 &&
          none[0].t_resolve_ms == 0.0 && none[0].t_shared_verify_ms == 0.0);
}

static void test_account_verify_classifier() {
    const uint32_t drafts4[4] = {10, 11, 12, 13};
    // All drafts accepted plus bonus row.
    const uint32_t all5[5] = {10, 11, 12, 13, 99};
    auto a = account_verify(5, all5, 5, drafts4, nullptr, 0, 0);
    CHECK(a.emitted == 5 && a.draft_accepted == 4 && a.draft_rejected == 0 &&
          a.correction == 0 && a.bonus == 1 && a.valid_rows == 5 &&
          a.rejected_count == 0 && !a.rollback && a.journal_restore_count == 0);
    // Mismatch at row 2: correction token emitted, rollback 2.
    const uint32_t mismatch[3] = {10, 11, 77};
    a = account_verify(5, mismatch, 3, drafts4, nullptr, 0, 0);
    CHECK(a.emitted == 3 && a.draft_accepted == 2 && a.draft_rejected == 2 &&
          a.correction == 1 && a.bonus == 0 && a.valid_rows == 3 &&
          a.rejected_count == 2 && a.rollback && a.journal_restore_count == 2);
    // Accepted EOS draft at row 1: stop, unverified bonus row in rejected_count.
    const uint32_t eos_accept[2] = {10, 11};
    a = account_verify(5, eos_accept, 2, drafts4, nullptr, 0, 11);
    CHECK(a.emitted == 2 && a.draft_accepted == 2 && a.draft_rejected == 2 &&
          a.correction == 0 && a.bonus == 0 && a.valid_rows == 2 &&
          a.rejected_count == 3 && a.rollback && a.journal_restore_count == 3);
    // Output-budget truncation with no EOS.
    a = account_verify(5, eos_accept, 2, drafts4, nullptr, 0, 0);
    CHECK(a.emitted == 2 && a.draft_accepted == 2 && a.draft_rejected == 2 &&
          a.correction == 0 && a.bonus == 0 && a.valid_rows == 2 &&
          a.rejected_count == 3 && a.journal_restore_count == 3);
    // Residual correction whose token id equals the draft: accept flag wins.
    const uint32_t residual_eq_draft[1] = {10};
    const uint8_t reject_flag[1] = {0};
    a = account_verify(4, residual_eq_draft, 1, drafts4, reject_flag, 1, 0);
    CHECK(a.emitted == 1 && a.draft_accepted == 0 && a.draft_rejected == 3 &&
          a.correction == 1 && a.bonus == 0 && a.valid_rows == 1 &&
          a.rejected_count == 3 && a.rollback && a.journal_restore_count == 3);
    // Accept row 0 then residual correction row 1.
    const uint32_t accept_then_res[2] = {10, 88};
    const uint8_t accept_flags[2] = {1, 0};
    a = account_verify(4, accept_then_res, 2, drafts4, accept_flags, 2, 0);
    CHECK(a.emitted == 2 && a.draft_accepted == 1 && a.draft_rejected == 2 &&
          a.correction == 1 && a.bonus == 0 && a.valid_rows == 2 &&
          a.rejected_count == 2 && a.journal_restore_count == 2);
    // EOS bonus at row V-1.
    const uint32_t eos_bonus[3] = {10, 11, 5};
    a = account_verify(3, eos_bonus, 3, drafts4, nullptr, 0, 5);
    CHECK(a.emitted == 3 && a.draft_accepted == 2 && a.draft_rejected == 0 &&
          a.correction == 0 && a.bonus == 1 && a.valid_rows == 3 &&
          a.rejected_count == 0 && !a.rollback);
    // V=1 bonus row (decode and prefill-emitting accounting shape).
    const uint32_t single[1] = {10};
    a = account_verify(1, single, 1, nullptr, nullptr, 0, 0);
    CHECK(a.emitted == 1 && a.draft_accepted == 0 && a.draft_rejected == 0 &&
          a.correction == 0 && a.bonus == 1 && a.valid_rows == 1 &&
          a.rejected_count == 0 && !a.rollback && a.journal_restore_count == 0);
    // Truncated to one token with V>1: accepted draft, no bonus.
    a = account_verify(5, single, 1, drafts4, nullptr, 0, 0);
    CHECK(a.emitted == 1 && a.draft_accepted == 1 && a.draft_rejected == 3 &&
          a.correction == 0 && a.bonus == 0 && a.valid_rows == 1 &&
          a.rejected_count == 4 && a.journal_restore_count == 4);
}

int main() {
    test_env();
    test_launch_and_shapes();
    test_solo_paths();
    test_ring_journal();
    test_compression_replay();
    test_selector_parse_and_derive();
    test_step_ledger_accounting();
    test_account_verify_classifier();
    test_graph_path_and_timing();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("decode_ledger host tests passed\n");
    return 0;
}
