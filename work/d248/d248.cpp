// D248 CPU source-extracted dependency witness.
// Reads pinned V/y20 source, extracts constants/predicates, models the host
// verification boundary for baseline V and the first-impossible-continuation
// pruning alternative, and measures paired complete host boundaries.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t kMaxSmallRows = 32;
constexpr uint32_t kMaxSmallRuns = 16;
constexpr uint32_t kMaxSparseQ = 8;

[[noreturn]] void fail(const char *what) {
    std::fprintf(stderr, "d248 fatal: %s\n", what);
    std::exit(2);
}

void require(bool ok, const char *what) {
    if (!ok) fail(what);
}

std::string read_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(("cannot open " + path).c_str());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct Src {
    std::string path;
    std::string text;
};

Src load_src(const std::string &path) {
    return {path, read_file(path)};
}

size_t count_substr(const std::string &s, const std::string &needle) {
    size_t n = 0, pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += needle.size();
    }
    return n;
}

void req(const Src &s, const std::string &needle, size_t expected = 1) {
    const size_t got = count_substr(s.text, needle);
    if (got != expected) {
        std::fprintf(stderr, "d248 anchor mismatch in %s: '%s' count=%zu expected=%zu\n",
                     s.path.c_str(), needle.c_str(), got, expected);
        std::exit(2);
    }
}

void req_present(const Src &s, const std::string &needle) {
    if (s.text.find(needle) == std::string::npos) {
        std::fprintf(stderr, "d248 missing anchor in %s: '%s'\n", s.path.c_str(), needle.c_str());
        std::exit(2);
    }
}

long long extract_uint_after(const Src &s, const std::string &anchor, const char *name) {
    const size_t pos = s.text.find(anchor);
    if (pos == std::string::npos || count_substr(s.text, anchor) != 1) {
        std::fprintf(stderr, "d248 extract anchor missing/ambiguous in %s: '%s'\n", s.path.c_str(),
                     anchor.c_str());
        std::exit(2);
    }
    size_t i = pos + anchor.size();
    while (i < s.text.size() && (s.text[i] == ' ' || s.text[i] == '\t')) ++i;
    if (i >= s.text.size() || s.text[i] < '0' || s.text[i] > '9') {
        std::fprintf(stderr, "d248 extract no integer for %s in %s\n", name, s.path.c_str());
        std::exit(2);
    }
    long long v = 0;
    while (i < s.text.size() && s.text[i] >= '0' && s.text[i] <= '9') {
        v = v * 10 + (s.text[i] - '0');
        ++i;
    }
    return v;
}

struct Pins {
    uint32_t kVocab = 0, kQLora = 0, kHidden = 0, kLayers = 0;
    uint32_t kMaxRows = 0, kAttnBatchRows = 0, kGatherBytes = 0;
    uint32_t kMaxBatchLogitsRows = 0, kSpecBatchRows = 0, kSpecMaxDrafts = 0, kSpecMaxRows = 0;
    uint32_t kSpecQMaxHeadRows = 0, kSpecQSlabRows = 0, kMaxShardedRuns = 0, kMaxShardedRows = 0;
    uint32_t kHeadChunkRows = 0, kIndexLogitsBytes = 0;
    uint32_t kMaxDraftBlock = 0, kDspine2Block = 0, kDspine2Slots = 0, kDspine2Pass1TopK = 0;
    uint32_t kDspine2HybridMaxRows = 0;
    uint32_t kSpecSlots = 0, kPickBytes = 0, kInlinePicks = 0, kRdmaInlineMaxBytes = 0;
    uint32_t kWorld = 0, kLinks = 0;
    uint32_t kSpecMaxActive = 0, kSpecMultiK = 0, kDspine2K = 0, kSuffixLimit = 0, kSuffixMin = 0;
    uint32_t kHeadRowsDefault = 43104;  // model-index input class: upper legal sharded width
    bool kAdaptive = true;
    float kDspine2MinCumProb = 0.30f;
};

Pins load_pins(const std::string &vroot, const std::string &y20cand) {
    const std::string src = vroot + "/runtime/src/";
    Src ri = load_src(src + "runtime_internal.hpp");
    Src fw = load_src(src + "forward.cpp");
    Src co = load_src(src + "collectives.cpp");
    Src sp = load_src(src + "spec.cpp");
    Src ma = load_src(src + "math.cpp");
    Src ds = load_src(src + "dspine2.cpp");
    Src eng = load_src(src + "engine.cpp");
    Src hdr = load_src(vroot + "/include/halomesh_engine.h");
    Src tr = load_src(vroot + "/transport/include/halomesh_transport.h");
    Src yfw = load_src(y20cand + "/runtime/src/forward.cpp");
    Src yds = load_src(y20cand + "/runtime/src/dspine2.cpp");

    Pins p;
    p.kVocab = uint32_t(extract_uint_after(ri, "constexpr int kVocab = ", "kVocab"));
    p.kQLora = uint32_t(extract_uint_after(ri, "constexpr int kQLora = ", "kQLora"));
    p.kHidden = uint32_t(extract_uint_after(ri, "constexpr int kHidden = ", "kHidden"));
    p.kLayers = uint32_t(extract_uint_after(ri, "constexpr int kLayers = ", "kLayers"));
    p.kMaxRows = uint32_t(extract_uint_after(hdr, "#define HM_STEP_PREFILL_RING_TOKENS ", "kMaxRows"));
    p.kAttnBatchRows = uint32_t(extract_uint_after(ri, "constexpr uint32_t kAttnBatchRows = kMaxRows / ", "kAttnBatchRows divisor"));
    p.kAttnBatchRows = p.kMaxRows / p.kAttnBatchRows;
    req(ri, "constexpr size_t kGatherBytes = size_t(kAttnBatchRows)*kQLora*2;");
    p.kGatherBytes = p.kAttnBatchRows * p.kQLora * 2u;
    req(ri, "constexpr uint32_t kMaxBatchLogitsRows = uint32_t(kGatherBytes/(size_t(kVocab)*sizeof(float)));");
    p.kMaxBatchLogitsRows = p.kGatherBytes / (p.kVocab * 4u);
    p.kSpecBatchRows = uint32_t(extract_uint_after(ri, "constexpr uint32_t kSpecBatchRows = ", "kSpecBatchRows"));
    p.kSpecMaxDrafts = uint32_t(extract_uint_after(ri, "constexpr uint32_t kSpecMaxDrafts = ", "kSpecMaxDrafts"));
    p.kSpecMaxRows = p.kSpecMaxDrafts + 1u;
    p.kSpecQMaxHeadRows = uint32_t(extract_uint_after(ri, "constexpr uint32_t kSpecQMaxHeadRows = ", "kSpecQMaxHeadRows"));
    p.kSpecQSlabRows = uint32_t(extract_uint_after(ri, "constexpr uint32_t kSpecQSlabRows = ", "kSpecQSlabRows"));
    p.kHeadChunkRows = uint32_t(extract_uint_after(ri, "constexpr unsigned kHeadChunkRows = ", "kHeadChunkRows"));
    const long long idx = extract_uint_after(ri, "constexpr size_t kIndexLogitsBytes = ", "kIndexLogitsBytes");
    req(ri, "constexpr size_t kIndexLogitsBytes = 128u << 20;");
    p.kIndexLogitsBytes = uint32_t(idx) << 20;
    p.kMaxDraftBlock = uint32_t(extract_uint_after(ri, "constexpr uint32_t kMaxDraftBlock = ", "kMaxDraftBlock"));
    p.kDspine2Block = uint32_t(extract_uint_after(ri, "constexpr int kDspine2Block = ", "kDspine2Block"));
    p.kDspine2Slots = uint32_t(extract_uint_after(ri, "constexpr uint32_t kDspine2Slots = ", "kDspine2Slots"));
    p.kDspine2Pass1TopK = uint32_t(extract_uint_after(ri, "constexpr uint32_t kDspine2Pass1TopK = ", "kDspine2Pass1TopK"));
    p.kDspine2HybridMaxRows = uint32_t(extract_uint_after(ri, "constexpr uint32_t kDspine2HybridMaxRows = ", "kDspine2HybridMaxRows"));
    p.kSpecSlots = uint32_t(extract_uint_after(hdr, "#define HM_STEP_MAX_SLOTS ", "kSpecSlots"));
    p.kRdmaInlineMaxBytes = uint32_t(extract_uint_after(tr, "#define HM_RDMA_INLINE_MAX_BYTES ", "kRdmaInlineMaxBytes"));
    p.kWorld = uint32_t(extract_uint_after(tr, "#define HM_RDMA_WORLD_SIZE ", "kWorld"));
    p.kLinks = uint32_t(extract_uint_after(tr, "#define HM_RDMA_LINKS ", "kLinks"));
    req(ri, "constexpr uint32_t kPickBytes = sizeof(float)+sizeof(uint16_t);");
    p.kPickBytes = 4u + 2u;
    req(ri, "constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES/kPickBytes;");
    p.kInlinePicks = p.kRdmaInlineMaxBytes / p.kPickBytes;
    req(fw, "constexpr uint32_t kMaxShardedRuns = kSpecQSlabRows;");
    req(fw, "constexpr uint32_t kMaxShardedRows = 2u * kSpecQSlabRows;");
    p.kMaxShardedRuns = p.kSpecQSlabRows;
    p.kMaxShardedRows = 2u * p.kSpecQSlabRows;

    req(ri, "uint32_t suffix_limit = 128, suffix_min = 4;");
    p.kSuffixLimit = 128;
    p.kSuffixMin = 4;
    req(ri, "uint32_t dspine2_k = kDspine2Block;");
    p.kDspine2K = p.kDspine2Block;
    req(ri, "uint32_t spec_max_active = 3, spec_multi_k = 2;");
    p.kSpecMaxActive = 3;
    p.kSpecMultiK = 2;
    req(ri, "float dspine2_min_cum_prob = 0.30f;");
    p.kDspine2MinCumProb = 0.30f;
    req(ri, "bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;");
    p.kAdaptive = true;
    req(ri, "if (!adaptive || active <= 1) return kSpecMaxDrafts;");
    req(ri, "if (active > max_active) return 0u;");
    req(ri, "unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);");

    // Predicates and structural branches used by the witness.
    req(ri, "inline bool spec_unfiltered(const SampleParams &sp) {");
    req(ri, "return sp.temperature > 0.f && sp.top_k == 0u && !(sp.top_p > 0.f && sp.top_p < 1.f);");
    req(ri, "inline uint32_t greedy_commit_count(const uint32_t *target, const uint32_t *drafts, uint32_t rows,");
    req(ri, "if ((eos && target[r] == eos) || (r+1 < rows && target[r] != drafts[r])) return r+1;");
    req(ri, "inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {");
    req(ri, "if (v == 0) v = 1;");
    req(ri, "hm_engine_status_t verify_one_hot(std::span<const uint32_t> drafts, unsigned remaining,");
    req(ri, "if (i == drafts.size() || token != drafts[i] || (eos && token == eos)) break;");
    req(ri, "inline bool use_cyclic_spec_verify(const Engine &e, uint32_t g) {");
    req(ri, "return g >= 1u && g <= 18u && e.fabric.connected && e.fabric.rdma &&");
    req(ri, "hm_engine_status_t cyclic_verify_exchange(Engine &e, uint32_t r0, uint32_t g, uint32_t count,");
    req(ri, "const uint32_t max_owned = (g + 2u) / 3u;");
    req(ri, "const uint32_t first_j = (me + 3u - (r0 % 3u)) % 3u;");
    req(ri, "for (uint32_t j = first_j; j < g; j += 3u) {");
    req(ri, "ex.length = max_owned * uint32_t(sizeof(RowDecision));");
    req(ri, "if ((dec.flags & 2u) || dec.tok >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;");
    req(ri, "if (emitted_tokens.size() >= remaining) {");
    req(ri, "if (!(row.flags & 2u)) continue;");
    req(ri, "const bool row_greedy = !(plan.slots[i].sp.temperature > 0.f);");

    req(sp, "SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,");
    req(sp, "if (spec_greedy(sp)) return SpecVerifyMode::Greedy;");
    req(sp, "if (pending_deterministic) return SpecVerifyMode::OneHot;");
    req(sp, "if (q_sharded_count >= rows - 1u) return SpecVerifyMode::Lossless;");
    req(sp, "if (q_sparse_count >= rows - 1u) return SpecVerifyMode::Lossless;");
    req(sp, "if (q_probs_size < size_t(rows - 1) * kVocab) return SpecVerifyMode::Missing;");
    req(sp, "const uint32_t actual_tokens = s.pending_draft_count + 1u;");
    req(sp, "slot_new_count[slot_idx] = actual_tokens;");
    req(sp, "if (actual_tokens > slot.token_count) any_grown = true;");
    req(sp, "static bool spec_q_reserve(Engine &e, SeqState &s, uint32_t count, uint32_t head_rows) {");
    req(sp, "if (!spec_unfiltered(s.sp) || !count || count > kMaxDraftBlock || !e.spec_q_logits ||");

    req(fw, "constexpr uint32_t kMaxShardedRuns = kSpecQSlabRows;");
    req(fw, "constexpr uint32_t kMaxShardedRows = 2u * kSpecQSlabRows;");
    req(fw, "if (!e.spec_q_logits || !e.w.head_rows || e.w.head_rows > kSpecQMaxHeadRows || e.cfg.rank >= 3)");
    req(fw, "if (run.count > kMaxDraftBlock + 1u || s->pending_q_sharded_count < run.count - 1u) continue;");
    req(fw, "const float inv_t_p = spec_inv_temp(s->sp.temperature);");
    req(fw, "if (u * dq.q_d < p_d) {");
    req(fw, "res_tasks[n_res++] = {run.slot_index,");
    req(fw, "select_sharded_owner(ps.w, ps.local_sum, vrng.uniform01(), owner, local_target);");
    req(fw, "bonus_tasks[n_bonus++]");
    req(fw, "if (s->pending_q_sharded && s->pending_q_probs.size() < size_t(count - 1) * kVocab) {");
    req(fw, "for (uint32_t qr = 0; qr + 1 < count; ++qr) {");
    req(fw, "const uint32_t want = std::min<uint32_t>(count, remaining);");
    req(fw, "const uint32_t g = std::min<uint32_t>(");
    req(fw, "{want-r0, avail, kMaxBatchLogitsRows});");
    req(fw, "if (use_cyclic_spec_verify(e, g)) {");
    req(fw, "st = gather_full_logits_batch_owned(e, logits, g, e.w.head_rows,");
    req(fw, "st = cyclic_verify_exchange(e, r0, g, count, remaining, sp.eos_token_id,");
    req_present(fw, "if (emitted_tokens.size() >= remaining) { stop = true; break; }");
    req_present(fw, "if (sp.eos_token_id != 0 && tok == sp.eos_token_id) {");
    req(fw, "uint32_t valid_rows = prefill ? count : spec_valid_rows(count, uint32_t(emitted_tokens.size()));");
    req_present(fw, "s->pending_draft_count = 0;");
    req_present(fw, "s->pending_q_probs.clear();");
    req_present(fw, "spec_q_release(e, *s);");
    req(fw, "if (sm.kind == 3) {");
    req(fw, "if (s) seq_reset(e, *s);");

    req(co, "if (score > best || (score == best && token < winner)) {");
    req(co, "ex.length = n*kPickBytes;");
    req(co, "const uint32_t need = hd ? 12u : 8u;");
    req(co, "const uint32_t stride = with_logits ? 8u : 4u;");
    req(co, "const uint32_t per_call = HM_RDMA_INLINE_MAX_BYTES / sizeof(float);");
    req(co, "if (tok == kPickError) return HM_ENGINE_E_HIP;");
    req(co, "void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,");
    req(co, "hm_engine_status_t exchange_softmax_stats(Engine &e, const float *local_max,");

    req(ma, "void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,");
    req(ma, "uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {");
    req(ma, "double u = rng.uniform01() * total;");
    req(ma, "uint64_t Rng::next() {");
    req(ma, "return double(next() >> 11) * 0x1.0p-53;");

    req(ds, "double dspine2_stream_min_cum_prob(double base_min_cum_prob, uint32_t active_streams) {");
    req(ds, "void dspine2_update_greedy_active(uint32_t bs, const Dspine2Batch &batch, uint32_t j,");
    req(ds, "if (j + 1u >= batch.slots[b].count || (min_cum_prob > 0.0 && cum_prob[b] < min_cum_prob))");
    req(ds, "if (cum < min_cum_prob) break;");
    req(ds, "seq.pending_draft_count = j + 1u;");
    req(ds, "if (!greedy && j + 1u >= target_k[b]) active_mask &= ~(1u << b);");
    req(ds, "if (eff_max_count <= 1u || !active_mask) return finish_hybrid();");

    // Pinned y20 candidate is the current integration tree; merge-only change is untouched here.
    require(yfw.text == fw.text, "y20 candidate forward.cpp differs from V");
    req_present(yds, "dspine2_merge_topk_unordered_fast");
    require(count_substr(ds.text, "dspine2_merge_topk_unordered_fast") == 0,
            "V dspine2 unexpectedly contains y20 fast merge");
    req(eng, "uint32_t grouped_min = 65;", 0);  // options live in runtime_internal.hpp
    req(ri, "uint32_t shortlist = 4096, grouped_min = 65;");
    return p;
}

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};

struct Cand {
    double k;
    double w;
    int id;
};

bool cmp_cand(const Cand &a, const Cand &b) {
    if (a.k != b.k) return a.k > b.k;
    return a.id < b.id;
}

// Host reimplementation of V math.cpp build_distribution, restricted to the
// sampled paths exercised here. Keeps the source's exact hot-set branch.
void build_distribution(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                        std::vector<double> &probs) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        const double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (!use_top_p && keep == n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double e = std::exp(double(logits[i]) * inv_t - maxv);
            probs[size_t(i)] = e;
            sum += e;
        }
        if (!(sum > 0.0)) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (double(logits[i]) * inv_t > double(logits[best]) * inv_t) best = i;
            probs.assign(size_t(n), 0.0);
            probs[size_t(best)] = 1.0;
            return;
        }
        const double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
        return;
    }
    std::vector<Cand> hot;
    hot.reserve(512);
    const double hot_cut = maxv - 18.0;
    if (keep < n) {
        for (int i = 0; i < n; ++i) {
            const double kv = double(logits[i]) * inv_t;
            if (kv >= hot_cut) hot.push_back({kv, 0.0, i});
        }
        if (int(hot.size()) >= keep) {
            bool exact_hot = false;
            if (!use_top_p) {
                std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
                std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
                hot.resize(size_t(keep));
                for (auto &c : hot) c.w = std::exp(c.k - maxv);
                exact_hot = true;
            } else {
                const int lim = std::min(int(hot.size()), keep);
                std::partial_sort(hot.begin(), hot.begin() + lim, hot.end(), cmp_cand);
                double total_for_p = 0.0;
                for (int i = 0; i < lim; ++i) {
                    hot[size_t(i)].w = std::exp(hot[size_t(i)].k - maxv);
                    total_for_p += hot[size_t(i)].w;
                }
                double cum = 0.0;
                const double need = double(top_p) * total_for_p;
                int kp = -1;
                for (int i = 0; i < lim; ++i) {
                    cum += hot[size_t(i)].w;
                    if (cum >= need) {
                        kp = i + 1;
                        break;
                    }
                }
                if (kp >= 1) {
                    hot.resize(size_t(kp));
                    exact_hot = true;
                }
            }
            if (exact_hot) {
                double sum = 0.0;
                for (const auto &c : hot) sum += c.w;
                if (!(sum > 0.0)) {
                    probs[size_t(hot[0].id)] = 1.0;
                    return;
                }
                const double inv_sum = 1.0 / sum;
                for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
                return;
            }
        }
    } else {
        double sum_all = 0.0;
        for (int i = 0; i < n; ++i) {
            const double e = std::exp(double(logits[i]) * inv_t - maxv);
            probs[size_t(i)] = e;
            sum_all += e;
            const double kv = double(logits[i]) * inv_t;
            if (kv >= hot_cut) hot.push_back({kv, e, i});
        }
        if (!hot.empty()) {
            const int lim = std::min(int(hot.size()), keep);
            const double need = double(top_p) * sum_all;
            int kp = -1;
            size_t best = 0;
            for (size_t i = 1; i < hot.size(); ++i)
                if (cmp_cand(hot[i], hot[best])) best = i;
            if (hot[best].w >= need) {
                hot[0] = hot[best];
                kp = 1;
            } else {
                const int probe = std::min(lim, 64);
                if (lim > probe) {
                    std::partial_sort(hot.begin(), hot.begin() + probe, hot.end(), cmp_cand);
                    double cum = 0.0;
                    for (int i = 0; i < probe; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) {
                            kp = i + 1;
                            break;
                        }
                    }
                }
                if (kp < 1) {
                    std::sort(hot.begin(), hot.end(), cmp_cand);
                    double cum = 0.0;
                    for (int i = 0; i < lim; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) {
                            kp = i + 1;
                            break;
                        }
                    }
                }
                if (kp >= 1) hot.resize(size_t(kp));
            }
            if (kp >= 1) {
                hot.resize(size_t(kp));
                std::fill(probs.begin(), probs.end(), 0.0);
                double sum = 0.0;
                for (const auto &c : hot) sum += c.w;
                if (!(sum > 0.0)) {
                    probs[size_t(hot[0].id)] = 1.0;
                    return;
                }
                const double inv_sum = 1.0 / sum;
                for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
                return;
            }
        }
        std::fill(probs.begin(), probs.end(), 0.0);
    }
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(logits[i]) * inv_t; };
    auto cmp_order = [&](int a, int b) {
        const double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    };
    if (keep < n) std::partial_sort(order.begin(), order.begin() + keep, order.end(), cmp_order);
    else std::sort(order.begin(), order.end(), cmp_order);
    if (use_top_p) {
        double sum = 0.0;
        std::vector<double> e(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
            sum += e[size_t(i)];
        }
        double cum = 0.0;
        const double need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
    }
    double sum = 0.0;
    std::vector<double> e(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) {
        probs[size_t(order[0])] = 1.0;
        return;
    }
    for (int i = 0; i < keep; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    const double u = rng.uniform01() * total;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

double spec_inv_temp(float t) { return 1.0 / double(std::max(t, 1e-5f)); }

struct SparseQ {
    uint32_t count = 0;
    uint32_t ids[kMaxSparseQ]{};
    double probs[kMaxSparseQ]{};
};

enum class Role : uint8_t { Accept = 0, Reject = 1, Bonus = 2, EosAccept = 3 };

struct RunSpec {
    uint32_t slot_index = 0;
    uint32_t seq_id = 0;
    uint32_t depth = 0;
    uint32_t count = 0;
    uint32_t emitted = 0;
    uint32_t processed = 0;
    uint32_t max_tokens = 0;
    uint64_t seed = 0;
    bool filtered = false;
    bool prefill = false;
    bool cancel = false;
    bool deterministic = false;
    bool has_sharded_q = false;
    bool has_sparse_q = true;
    bool dense_q = false;
    uint32_t pending_q_sharded_count = 0;
    uint32_t reject_at = UINT32_MAX;
    uint32_t eos_at = UINT32_MAX;
    uint32_t drafts[kMaxSmallRows]{};
    Role roles[kMaxSmallRows]{};
};

struct BatchFixture {
    Pins pins;
    uint32_t step_id = 1;
    uint32_t eos = 1;
    bool filtered = false;
    bool cyclic = true;
    bool fabric = true;
    std::vector<RunSpec> runs;
    std::vector<std::vector<float>> templates;  // [role * kMaxSmallRows + row]
    std::vector<uint8_t> template_ready;
    std::vector<float> q_logits;
    std::vector<std::vector<double>> q_cum;  // per role,row residual/bonus cumulative for device model
    std::vector<std::vector<uint32_t>> q_tok;  // tokens parallel to q_cum
    std::vector<uint32_t> q_ready;
};

Role role_for(const RunSpec &r, uint32_t row) {
    if (r.eos_at != UINT32_MAX && row == r.eos_at) return Role::EosAccept;
    if (r.reject_at != UINT32_MAX && row == r.reject_at) return Role::Reject;
    if (row + 1u >= r.count) return Role::Bonus;
    return Role::Accept;
}

void make_template(const Pins &p, bool filtered, uint32_t eos, Role role, uint32_t row,
                   std::vector<float> &out) {
    out.assign(size_t(p.kVocab), -1000.f);
    const uint32_t draft = (role == Role::EosAccept) ? eos : (1000u + row);
    if (filtered) {
        if (role == Role::Reject || role == Role::Bonus) {
            for (uint32_t i = 0; i < 40u; ++i) out[2000u + i] = 20.f;
        } else {
            out[draft] = 30.f;
            uint32_t n = 0;
            for (uint32_t t = 2000u; t < 2000u + 40u && n < 39u; ++t) {
                if (t == draft) continue;
                out[t] = 20.f;
                ++n;
            }
        }
    } else {
        if (role == Role::Reject || role == Role::Bonus) {
            for (uint32_t i = 0; i < 4u; ++i) out[2000u + i] = 0.f;
        } else {
            out[draft] = 60.f;
            for (uint32_t i = 0; i < 4u; ++i)
                if (2000u + i != draft) out[2000u + i] = 0.f;
        }
    }
}

void ensure_template(BatchFixture &f, Role role, uint32_t row) {
    const uint32_t idx = uint32_t(role) * kMaxSmallRows + row;
    if (idx >= f.templates.size()) {
        f.templates.resize(idx + 1);
        f.template_ready.resize(idx + 1, 0);
    }
    if (!f.template_ready[idx]) {
        make_template(f.pins, f.filtered, f.eos, role, row, f.templates[idx]);
        f.template_ready[idx] = 1;
    }
}

const std::vector<float> &row_logits(BatchFixture &f, const RunSpec &r, uint32_t row) {
    const Role role = role_for(r, row);
    ensure_template(f, role, row);
    return f.templates[uint32_t(role) * kMaxSmallRows + row];
}

void ensure_q_logits(BatchFixture &f) {
    if (!f.q_logits.empty()) return;
    f.q_logits.assign(size_t(f.pins.kVocab), -1000.f);
    f.q_logits[1] = 0.f;  // eos
    for (uint32_t r = 0; r < kMaxSmallRows; ++r) f.q_logits[1000u + r] = 0.f;
}

SparseQ sparse_for(const RunSpec &r, uint32_t row, uint32_t eos) {
    SparseQ q{};
    q.count = 1;
    if (r.eos_at == row) {
        q.ids[0] = eos;
    } else {
        q.ids[0] = 1000u + row;
    }
    q.probs[0] = 0.5;
    return q;
}

void setup_run(BatchFixture &f, RunSpec &r, const std::string &pattern) {
    r.count = r.depth + 1u;
    if (r.count > kMaxSmallRows) fail("depth too large");
    for (uint32_t row = 0; row < r.count; ++row) {
        const Role role = role_for(r, row);
        r.roles[row] = role;
        if (row + 1u < r.count) {
            if (role == Role::EosAccept) r.drafts[row] = f.eos;
            else r.drafts[row] = 1000u + row;
        } else {
            r.drafts[row] = UINT32_MAX;
        }
        ensure_template(f, role, row);
    }
    if (r.dense_q) ensure_q_logits(f);
    (void)pattern;
}

void set_pattern(BatchFixture &f, RunSpec &r, const std::string &pattern) {
    const uint32_t count = r.depth + 1u;
    r.count = count;
    r.reject_at = UINT32_MAX;
    r.eos_at = UINT32_MAX;
    r.max_tokens = 0;
    if (pattern == "full") {
    } else if (pattern == "first") {
        r.reject_at = 0;
    } else if (pattern == "middle") {
        r.reject_at = (count >= 2u) ? (count - 2u) / 2u : 0u;
    } else if (pattern == "last") {
        r.reject_at = (count >= 2u) ? (count - 2u) : 0u;
    } else if (pattern == "eos_first") {
        r.eos_at = 0;
    } else if (pattern == "eos_middle") {
        r.eos_at = (count >= 2u) ? (count - 2u) / 2u : 0u;
    } else if (pattern == "eos_last") {
        r.eos_at = (count >= 2u) ? (count - 2u) : 0u;
    } else if (pattern == "clip") {
        r.max_tokens = r.emitted + 2u;
    } else if (pattern == "cancel") {
        r.cancel = true;
    } else {
        fail("unknown pattern");
    }
    setup_run(f, r, pattern);
}

struct ExchangeLog {
    std::array<std::vector<uint32_t>, 3> lengths;
    std::array<uint32_t, 3> calls{};
    bool early_return = false;
    bool geometry_ok = true;
    void call(int rank, uint32_t len) {
        if (rank < 0 || rank >= 3) fail("bad rank");
        lengths[rank].push_back(len);
        ++calls[rank];
    }
    void finish() {
        geometry_ok = (calls[0] == calls[1] && calls[1] == calls[2]);
        if (geometry_ok) {
            for (uint32_t i = 0; i < calls[0]; ++i) {
                if (lengths[0][i] != lengths[1][i] || lengths[1][i] != lengths[2][i]) {
                    geometry_ok = false;
                    break;
                }
            }
        }
        early_return = !geometry_ok;
    }
};

struct RowDecision {
    uint32_t tok;
    uint32_t flags;  // bit0 accepted, bit1 error
};

struct RowRecord {
    uint32_t r = 0;
    uint32_t tok = 0;
    bool acc = false;
    double u = 0.0;
    double u2 = 0.0;
    bool has_u2 = false;
    bool operator==(const RowRecord &) const = default;
};

struct RunTrace {
    int status = 0;
    std::vector<RowRecord> reachable;
    uint32_t valid_rows = 0;
    uint32_t emitted_out = 0;
    uint32_t processed_out = 0;
    bool finished = false;
    uint32_t pending_draft_count = 0;
    bool pending_q_deterministic = false;
    uint32_t pending_q_probs_size = 0;
    uint32_t pending_q_sharded_count = 0;
    uint32_t pending_q_sparse_count = 0;
    std::vector<uint32_t> history_tail;
    uint32_t work_units = 0;  // distribution constructions / equivalent host units
    bool operator==(const RunTrace &o) const {
        return status == o.status && reachable == o.reachable && valid_rows == o.valid_rows &&
               emitted_out == o.emitted_out && processed_out == o.processed_out &&
               finished == o.finished && pending_draft_count == o.pending_draft_count &&
               pending_q_deterministic == o.pending_q_deterministic &&
               pending_q_probs_size == o.pending_q_probs_size &&
               pending_q_sharded_count == o.pending_q_sharded_count &&
               pending_q_sparse_count == o.pending_q_sparse_count &&
               history_tail == o.history_tail;
    }
};

struct BatchTrace {
    std::vector<RunTrace> runs;
    int status = 0;
    bool exchange_ok = true;
    bool packet_geometry_ok = true;
    uint32_t total_work = 0;
    bool operator==(const BatchTrace &o) const {
        return runs == o.runs && status == o.status && exchange_ok == o.exchange_ok &&
               packet_geometry_ok == o.packet_geometry_ok;
    }
};

struct Timing {
    double ns = 0.0;
};

double now_ns() {
    timespec ts{};
    require(clock_gettime(CLOCK_MONOTONIC_RAW, &ts) == 0, "clock_gettime");
    return double(ts.tv_sec) * 1e9 + double(ts.tv_nsec);
}

struct SampleParamsView {
    float temperature = 1.f;
    uint32_t top_k = 0;
    float top_p = 1.f;
};
SampleParamsView sample_view(const RunSpec &r);

// Host verify_one_row model for general lossless path.
int verify_one_row(BatchFixture &f, const RunSpec &r, uint32_t row, uint32_t count,
                   uint32_t r0, uint32_t j, uint32_t rank, bool candidate, bool use_sparse,
                   std::vector<double> &p_probs, std::vector<double> &residual,
                   std::vector<double> &q_probs, const std::vector<float> *q_raw,
                   uint32_t &out_tok, bool &out_acc, RowRecord &rec, uint32_t &work_units,
                   bool &err) {
    (void)r0;
    (void)rank;
    (void)candidate;
    err = false;
    const auto &logits = row_logits(f, r, row);
    const SampleParamsView sp = sample_view(r);
    build_distribution(logits.data(), int(f.pins.kVocab), sp.temperature, sp.top_k, sp.top_p,
                       p_probs);
    ++work_units;
    Rng vrng(mix64(r.seed ^ (f.step_id * 0x9e3779b97f4a7c15ULL) ^
                   (uint64_t(r.seq_id) << 32) ^ uint64_t(r.emitted + r0 + j) ^
                   0xD1B54A32D192ED03ULL));
    rec = {};
    rec.r = r0 + j;
    if (row + 1u < count) {
        const uint32_t d = r.drafts[row];
        if (d >= f.pins.kVocab) {
            err = true;
            return 0;
        }
        double qd = 0.0;
        SparseQ sq{};
        if (use_sparse) {
            sq = sparse_for(r, row, f.eos);
            for (uint32_t ci = 0; ci < sq.count; ++ci)
                if (sq.ids[ci] == d) {
                    qd = sq.probs[ci];
                    break;
                }
        } else {
            build_distribution(q_raw->data(), int(f.pins.kVocab), sp.temperature, 0u, 1.f, q_probs);
            ++work_units;
            if (d < q_probs.size()) qd = q_probs[d];
        }
        if (!(qd > 0.0 && qd <= 1.0)) {
            err = true;
            return 0;
        }
        const double u = vrng.uniform01();
        rec.u = u;
        if (u * qd < p_probs[d]) {
            out_tok = d;
            out_acc = true;
            rec.tok = d;
            rec.acc = true;
            return 0;
        }
        std::copy(p_probs.begin(), p_probs.end(), residual.begin());
        if (use_sparse) {
            for (uint32_t ci = 0; ci < sq.count; ++ci) {
                const uint32_t tid = sq.ids[ci];
                if (tid < uint32_t(f.pins.kVocab)) {
                    const double rv = residual[tid] - sq.probs[ci];
                    residual[tid] = rv > 0.0 ? rv : 0.0;
                }
            }
        } else {
            for (int t = 0; t < int(f.pins.kVocab); ++t) {
                const double qv = q_probs[size_t(t)];
                const double rv = p_probs[size_t(t)] > qv ? p_probs[size_t(t)] - qv : 0.0;
                residual[size_t(t)] = rv;
            }
        }
        double z = 0.0;
        for (int t = 0; t < int(f.pins.kVocab); ++t) z += residual[size_t(t)];
        if (!(z > 0.0) || !std::isfinite(z)) {
            err = true;
            return 0;
        }
        out_tok = sample_distribution(residual, vrng);
        out_acc = false;
        rec.tok = out_tok;
        rec.acc = false;
        rec.u2 = vrng.uniform01();
        rec.has_u2 = true;
        return 0;
    }
    out_tok = sample_distribution(p_probs, vrng);
    out_acc = false;
    rec.tok = out_tok;
    rec.acc = false;
    rec.u = vrng.uniform01();
    return 0;
}

SampleParamsView sample_view(const RunSpec &r) {
    SampleParamsView sp{};
    sp.temperature = 1.f;
    if (r.filtered) {
        sp.top_k = 40;
        sp.top_p = 1.f;
    } else {
        sp.top_k = 0;
        sp.top_p = 1.f;
    }
    return sp;
}

// cyclic_verify_exchange local pre-exchange computation.
struct CyclicLocal {
    std::array<RowDecision, 16> dec{};
    uint32_t max_owned = 0;
    uint32_t first_j = 0;
    uint32_t g = 0;
    bool skipped_any = false;
    uint32_t work_units = 0;
    uint32_t skipped_rows = 0;
    std::vector<RowRecord> computed;
    double ns = 0.0;
};

CyclicLocal cyclic_local_rank(BatchFixture &f, const RunSpec &r, uint32_t r0, uint32_t g,
                              uint32_t count, uint32_t remaining, uint32_t rank,
                              bool candidate, bool use_sparse, const std::vector<float> *q_raw,
                              bool time_it) {
    CyclicLocal out;
    out.g = g;
    out.max_owned = (g + 2u) / 3u;
    out.first_j = (rank + 3u - (r0 % 3u)) % 3u;
    const double t0 = time_it ? now_ns() : 0.0;
    std::vector<double> p_probs, residual, q_probs;
    if (!use_sparse) q_probs.assign(size_t(f.pins.kVocab), 0.0);
    residual.assign(size_t(f.pins.kVocab), 0.0);
    bool local_stop = false;
    for (uint32_t j = out.first_j; j < g; j += 3u) {
        const uint32_t idx = j / 3u;
        if (candidate && local_stop) {
            out.dec[idx] = {0u, 0u};
            out.skipped_any = true;
            ++out.skipped_rows;
            continue;
        }
        if (candidate && remaining != UINT32_MAX && j >= remaining) {
            out.dec[idx] = {0u, 0u};
            out.skipped_any = true;
            ++out.skipped_rows;
            local_stop = true;
            continue;
        }
        uint32_t tok = 0;
        bool acc = false;
        RowRecord rec{};
        bool err = false;
        uint32_t wu = 0;
        verify_one_row(f, r, r0 + j, count, r0, j, int(rank), candidate, use_sparse, p_probs,
                       residual, q_probs, q_raw, tok, acc, rec, wu, err);
        out.work_units += wu;
        if (err || tok >= f.pins.kVocab) {
            out.dec[idx] = {0u, 2u};
            local_stop = true;
        } else {
            out.dec[idx] = {tok, acc ? 1u : 0u};
            out.computed.push_back(rec);
            if (candidate) {
                if (!acc) local_stop = true;
                else if (r.eos_at != UINT32_MAX && tok == f.eos) local_stop = true;
            }
        }
    }
    if (time_it) out.ns = now_ns() - t0;
    return out;
}

struct CyclicResult {
    int status = 0;
    std::vector<uint32_t> emitted;
    std::vector<RowRecord> reachable;
    uint32_t work_units = 0;
    uint32_t skipped_rows = 0;
    bool stop = false;
    double ns[3]{};
    std::vector<uint32_t> exchange_lengths;
    bool geometry_ok = true;
};

CyclicResult cyclic_chunk(BatchFixture &f, const RunSpec &r, uint32_t r0, uint32_t g,
                          uint32_t count, uint32_t remaining, bool candidate, bool use_sparse,
                          const std::vector<float> *q_raw, bool time_it,
                          const std::array<std::array<int, 3>, 3> &links) {
    CyclicResult res;
    std::array<CyclicLocal, 3> loc;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        const double t0 = time_it ? now_ns() : 0.0;
        loc[rank] = cyclic_local_rank(f, r, r0, g, count, remaining, rank, candidate, use_sparse,
                                      q_raw, false);
        // Exchange packet packing/copy is part of the host boundary.
        std::array<uint8_t, 96> packet{};
        const uint32_t len = loc[rank].max_owned * uint32_t(sizeof(RowDecision));
        require(len <= packet.size(), "cyclic packet too large");
        std::memcpy(packet.data(), loc[rank].dec.data(), len);
        volatile uint8_t sink = packet[0];
        (void)sink;
        loc[rank].ns = time_it ? (now_ns() - t0) : 0.0;
        res.ns[rank] = loc[rank].ns;
        res.work_units += loc[rank].work_units;
        res.skipped_rows += loc[rank].skipped_rows;
        res.exchange_lengths.push_back(len);
    }
    const uint32_t expected_len = loc[0].max_owned * uint32_t(sizeof(RowDecision));
    for (uint32_t rank = 0; rank < 3u; ++rank)
        if (loc[rank].max_owned * uint32_t(sizeof(RowDecision)) != expected_len)
            res.geometry_ok = false;
    const double trep = time_it ? now_ns() : 0.0;
    std::vector<uint32_t> history_stub;
    history_stub.reserve(g + 4u);
    for (uint32_t i = 0; i < 4u; ++i) history_stub.push_back(50000u + i);
    for (uint32_t j = 0; j < g; ++j) {
        const uint32_t rr = r0 + j;
        if (res.emitted.size() >= remaining) {
            res.stop = true;
            break;
        }
        const uint32_t owner = rr % 3u;
        const uint32_t idx = j / 3u;
        const RowDecision dec = loc[owner].dec[idx];
        if ((dec.flags & 2u) || dec.tok >= f.pins.kVocab) {
            res.status = 9;  // HM_ENGINE_E_PROTOCOL
            return res;
        }
        res.emitted.push_back(dec.tok);
        RowRecord rec{};
        rec.r = rr;
        rec.tok = dec.tok;
        rec.acc = (dec.flags & 1u) != 0;
        // Reachable RNG records: recompute the draws for this reachable row on the owner.
        {
            std::vector<double> p_probs, residual, q_probs;
            std::vector<uint32_t> dummy_emitted;
            // Record only deterministic RNG inputs/values used by acceptance/residual.
            if (rr + 1u < count) {
                const uint32_t d = r.drafts[rr];
                Rng vrng(mix64(r.seed ^ (f.step_id * 0x9e3779b97f4a7c15ULL) ^
                               (uint64_t(r.seq_id) << 32) ^ uint64_t(r.emitted + rr) ^
                               0xD1B54A32D192ED03ULL));
                rec.u = vrng.uniform01();
                if (!rec.acc) {
                    rec.u2 = vrng.uniform01();
                    rec.has_u2 = true;
                }
                (void)d;
            } else {
                Rng vrng(mix64(r.seed ^ (f.step_id * 0x9e3779b97f4a7c15ULL) ^
                               (uint64_t(r.seq_id) << 32) ^ uint64_t(r.emitted + rr) ^
                               0xD1B54A32D192ED03ULL));
                rec.u = vrng.uniform01();
            }
        }
        res.reachable.push_back(rec);
        history_stub.push_back(dec.tok);
        if (rr + 1u < count) {
            if (dec.flags & 1u) {
                if (f.eos != 0 && dec.tok == f.eos) {
                    res.stop = true;
                    break;
                }
                continue;
            }
            res.stop = true;
            break;
        }
    }
    if (time_it) {
        const double replay_ns = now_ns() - trep;
        for (uint32_t rank = 0; rank < 3u; ++rank) res.ns[rank] += replay_ns;
    }
    (void)links;
    return res;
}

// General lossless per-run path (handles cyclic and sequential chunks).
struct GeneralResult {
    RunTrace trace;
    double rank_ns[3]{};
    bool exchange_ok = true;
    bool packet_geometry_ok = true;
    uint32_t work_units = 0;
    uint32_t skipped_rows = 0;
    std::array<std::vector<uint32_t>, 3> exchange_log;
};

GeneralResult run_general_run(BatchFixture &f, const RunSpec &r, bool candidate, bool use_sparse,
                              bool dense_prebuild, bool time_it,
                              const std::array<std::array<int, 3>, 3> &links) {
    GeneralResult out;
    out.trace.status = 0;
    if (r.cancel) {
        out.trace.valid_rows = 0;
        out.trace.emitted_out = r.emitted;
        out.trace.processed_out = r.processed;
        out.trace.pending_draft_count = 0;
        out.trace.pending_q_deterministic = false;
        out.trace.pending_q_sharded_count = 0;
        out.trace.pending_q_sparse_count = 0;
        out.trace.history_tail = {r.emitted, r.processed};
        return out;
    }
    const uint32_t count = r.count;
    const uint32_t remaining =
        r.max_tokens ? (r.max_tokens > r.emitted ? r.max_tokens - r.emitted : 0u) : UINT32_MAX;
    if (!remaining) {
        out.trace.status = 9;
        return out;
    }
    const uint32_t want = std::min<uint32_t>(count, remaining);
    std::array<double, 3> ns{};
    std::vector<uint32_t> emitted_tokens;
    std::vector<RowRecord> reachable;
    bool stop = false;
    uint32_t status = 0;

    const bool cyclic_mode = f.cyclic && f.fabric && !dense_prebuild && want >= 1u && want <= 18u;
    if (cyclic_mode) {
        uint32_t r0 = 0;
        while (r0 < want && !stop && status == 0) {
            const uint32_t avail = count - r0;
            const uint32_t g = std::min<uint32_t>({want - r0, avail, f.pins.kMaxBatchLogitsRows});
            CyclicResult cr = cyclic_chunk(f, r, r0, g, count, remaining, candidate, use_sparse,
                                           nullptr, time_it, links);
            for (uint32_t rank = 0; rank < 3u; ++rank) ns[rank] += cr.ns[rank];
            out.work_units += cr.work_units;
            out.skipped_rows += cr.skipped_rows;
            if (status == 0) {
                status = uint32_t(cr.status);
                if (status == 0) {
                    emitted_tokens.insert(emitted_tokens.end(), cr.emitted.begin(), cr.emitted.end());
                    reachable.insert(reachable.end(), cr.reachable.begin(), cr.reachable.end());
                    stop = cr.stop;
                }
            }
            if (!cr.geometry_ok) out.packet_geometry_ok = false;
            r0 += g;
        }
    } else {
        for (uint32_t rank = 0; rank < 3u; ++rank) {
            const double t0 = time_it ? now_ns() : 0.0;
            uint32_t work = 0;
            uint32_t skipped = 0;
            std::vector<uint32_t> rank_emitted;
            std::vector<RowRecord> rank_reachable;
            bool rank_stop = false;
            uint32_t rank_status = 0;
            std::vector<double> p_probs, residual, q_probs;
            residual.assign(size_t(f.pins.kVocab), 0.0);
            if (!use_sparse) q_probs.assign(size_t(f.pins.kVocab), 0.0);
            std::vector<double> q_prebuilt;
            std::vector<std::vector<float>> q_raw_stored;
            if (dense_prebuild && count > 1u) {
                const uint32_t drafts = count - 1u;
                ensure_q_logits(f);
                if (!candidate) {
                    for (uint32_t qr = 0; qr < drafts; ++qr) {
                        build_distribution(f.q_logits.data(), int(f.pins.kVocab), 1.f, 0u, 1.f,
                                           q_probs);
                        ++work;
                        q_prebuilt.insert(q_prebuilt.end(), q_probs.begin(), q_probs.end());
                    }
                } else {
                    q_raw_stored.resize(drafts);
                    for (uint32_t qr = 0; qr < drafts; ++qr) {
                        q_raw_stored[qr] = f.q_logits;
                        volatile float sink = q_raw_stored[qr][0];
                        (void)sink;
                    }
                }
            }
            uint32_t r0 = 0;
            while (r0 < want && !rank_stop && rank_status == 0) {
                const uint32_t avail = count - r0;
                const uint32_t g = std::min<uint32_t>({want - r0, avail, f.pins.kMaxBatchLogitsRows});
                // Non-cyclic gather_full_logits_batch then sequential row loop.
                for (uint32_t j = 0; j < g; ++j) {
                    const uint32_t rr = r0 + j;
                    if (rank_emitted.size() >= remaining) {
                        rank_stop = true;
                        break;
                    }
                    uint32_t tok = 0;
                    bool acc = false;
                    RowRecord rec{};
                    bool err = false;
                    uint32_t wu = 0;
                    const std::vector<float> *qraw = nullptr;
                    if (!use_sparse) {
                        ensure_q_logits(f);
                        if (dense_prebuild && candidate) {
                            if (rr < q_raw_stored.size()) qraw = &q_raw_stored[rr];
                            else qraw = &f.q_logits;
                        } else {
                            qraw = &f.q_logits;
                        }
                    }
                    verify_one_row(f, r, rr, count, r0, j, int(rank), candidate, use_sparse,
                                   p_probs, residual, q_probs, qraw, tok, acc, rec, wu, err);
                    work += wu;
                    if (err || tok >= f.pins.kVocab) {
                        rank_status = 9;
                        break;
                    }
                    rank_emitted.push_back(tok);
                    rank_reachable.push_back(rec);
                    if (rr + 1u < count) {
                        if (acc) {
                            if (f.eos != 0 && tok == f.eos) {
                                rank_stop = true;
                                break;
                            }
                            continue;
                        }
                        rank_stop = true;
                        break;
                    }
                }
                r0 += g;
            }
            out.work_units += work;
            out.skipped_rows += skipped;
            if (rank == 0) {
                status = rank_status;
                emitted_tokens = rank_emitted;
                reachable = rank_reachable;
                stop = rank_stop;
            } else {
                if (rank_status != status || rank_emitted != emitted_tokens ||
                    !(rank_reachable == reachable))
                    out.exchange_ok = false;
            }
            ns[rank] = time_it ? (now_ns() - t0) : 0.0;
        }
    }
    for (uint32_t rank = 0; rank < 3u; ++rank) out.rank_ns[rank] = ns[rank];
    out.trace.status = int(status);
    out.trace.reachable = reachable;
    if (status == 0) {
        out.trace.valid_rows =
            std::max<uint32_t>(1u, std::min<uint32_t>(count, uint32_t(emitted_tokens.size())));
        out.trace.emitted_out = r.emitted + uint32_t(emitted_tokens.size());
        out.trace.processed_out = r.processed + out.trace.valid_rows;
        out.trace.finished = false;
        for (uint32_t tok : emitted_tokens)
            if (f.eos && tok == f.eos) out.trace.finished = true;
        out.trace.pending_draft_count = 0;
        out.trace.pending_q_deterministic = false;
        out.trace.pending_q_probs_size = 0;
        out.trace.pending_q_sharded_count = 0;
        out.trace.pending_q_sparse_count = 0;
        out.trace.history_tail = {50000u, 50001u, 50002u, 50003u};
        for (uint32_t tok : emitted_tokens) out.trace.history_tail.push_back(tok);
    }
    out.trace.work_units = out.work_units;
    return out;
}

// Sharded unfiltered verification host model.
struct ShardedStats {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3]{};
    float local_max[3]{};
    float local_sum[3]{};
    float draft_logit = -INFINITY;
    bool ok = false;
};

bool combine_stats(const float lm[3], const float ls[3], ShardedStats &out) {
    float global_max = -INFINITY;
    for (int r = 0; r < 3; ++r) {
        if (std::isnan(lm[r]) || (std::isinf(lm[r]) && lm[r] > 0.f)) return false;
        if (!std::isfinite(ls[r]) || ls[r] < 0.f) return false;
        out.local_max[r] = lm[r];
        out.local_sum[r] = ls[r];
        if (lm[r] > global_max) global_max = lm[r];
    }
    if (!std::isfinite(global_max)) return false;
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        const double wr = (ls[r] > 0.f && std::isfinite(lm[r]))
                              ? double(ls[r]) * std::exp(double(lm[r]) - double(global_max))
                              : 0.0;
        out.w[r] = wr;
        total += wr;
    }
    if (!(total > 0.0) || !std::isfinite(total)) return false;
    out.max_v = global_max;
    out.sum_v = total;
    out.draft_logit = -INFINITY;
    out.ok = true;
    return true;
}

void select_owner(const double w[3], const float local_sum[3], double u_unit, int &owner,
                  float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) {
                owner = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        rem = w[owner];
    }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = float(frac * double(local_sum[owner]));
}

struct LocalShardStats {
    float max[16][3]{};
    float sum[16][3]{};
    float draft[16][3]{};
};

uint32_t shard_offset(uint32_t dim, int rank) {
    const uint32_t blocks = dim / 32u;
    const uint32_t base = blocks / 3u;
    const uint32_t rem = blocks % 3u;
    uint32_t off = 0;
    for (int r = 0; r < rank; ++r) off += (base + (r < int(rem) ? 1u : 0u)) * 32u;
    return off;
}
uint32_t shard_size(uint32_t dim, int rank) {
    const uint32_t blocks = dim / 32u;
    const uint32_t base = blocks / 3u;
    const uint32_t rem = blocks % 3u;
    return (base + (rank < int(rem) ? 1u : 0u)) * 32u;
}

void compute_local_stats(BatchFixture &f, const RunSpec &r, uint32_t row, uint32_t draft_tok,
                         float inv_t, LocalShardStats &out) {
    const auto &logits = row_logits(f, r, row);
    for (int rank = 0; rank < 3; ++rank) {
        const uint32_t off = shard_offset(f.pins.kVocab, rank);
        const uint32_t n = shard_size(f.pins.kVocab, rank);
        float m = -INFINITY;
        for (uint32_t c = 0; c < n; ++c) {
            const float v = logits[off + c] * inv_t;
            if (v > m) m = v;
        }
        float sum = 0.f;
        if (std::isfinite(m)) {
            for (uint32_t c = 0; c < n; ++c) sum += float(std::exp(double(logits[off + c]) * inv_t - double(m)));
        }
        float dl = -INFINITY;
        if (draft_tok >= off && draft_tok - off < n) dl = logits[draft_tok];
        out.max[row][rank] = m;
        out.sum[row][rank] = sum;
        out.draft[row][rank] = dl;
    }
}

struct ShardedResult {
    BatchTrace trace;
    double rank_ns[3]{};
    bool exchange_ok = true;
    bool geometry_ok = true;
    uint32_t work_units = 0;
};

ShardedResult run_sharded_batch(BatchFixture &f, bool candidate, bool time_it) {
    ShardedResult out;
    const double tprep = time_it ? now_ns() : 0.0;
    // Build qruns/vrows for qualifying runs (legal shapes all fit one head chunk).
    struct QRun {
        const RunSpec *run;
        uint32_t first_head;
        uint32_t vrow_base;
        uint32_t remaining;
        float inv_t_p;
        LocalShardStats ls;
    };
    struct VRow {
        uint32_t head_row;
        uint32_t chunk_first;
        uint32_t draft_tok;
        float inv_t_p;
    };
    std::vector<QRun> qruns;
    std::vector<VRow> vrows;
    uint32_t head_offset[kMaxSmallRuns]{};
    uint32_t head_size = 0;
    for (uint32_t i = 0; i < f.runs.size(); ++i) {
        head_offset[i] = head_size;
        head_size += f.runs[i].count;
    }
    for (uint32_t i = 0; i < f.runs.size(); ++i) {
        const RunSpec &r = f.runs[i];
        if (r.prefill || r.count <= 1u || !r.has_sharded_q || r.deterministic || !r.has_sparse_q)
            continue;
        if (r.filtered) continue;
        if (r.count > f.pins.kMaxDraftBlock + 1u ||
            r.pending_q_sharded_count < r.count - 1u)
            continue;
        if (r.max_tokens != 0 && r.emitted >= r.max_tokens) continue;
        if (qruns.size() >= f.pins.kMaxShardedRuns ||
            vrows.size() + r.count > f.pins.kMaxShardedRows)
            continue;
        const uint32_t first = head_offset[i];
        QRun qr{};
        qr.run = &r;
        qr.first_head = first;
        qr.vrow_base = uint32_t(vrows.size());
        qr.remaining = r.max_tokens ? (r.max_tokens - r.emitted) : UINT32_MAX;
        qr.inv_t_p = float(spec_inv_temp(1.f));
        for (uint32_t row = 0; row < r.count; ++row) {
            uint32_t dtok = UINT32_MAX;
            if (row + 1u < r.count) {
                dtok = r.drafts[row];
                if (dtok >= f.pins.kVocab) {
                    out.trace.status = 9;
                    return out;
                }
            }
            // head_chunk(first+row, head_size, head_rows): one chunk for legal shapes.
            const uint32_t cap =
                std::min<uint32_t>(f.pins.kHeadChunkRows,
                                   f.pins.kIndexLogitsBytes / (f.pins.kHeadRowsDefault * 4u));
            const uint32_t chunks = (head_size + cap - 1u) / cap;
            const uint32_t rows_per_chunk = (head_size + chunks - 1u) / chunks;
            const uint32_t chunk_first = (first + row) / rows_per_chunk * rows_per_chunk;
            vrows.push_back({first + row, chunk_first, dtok, qr.inv_t_p});
        }
        qruns.push_back(qr);
    }
    const double prep_ns = time_it ? (now_ns() - tprep) : 0.0;
    // Precompute sharded local stats once per qrun/row (device kernel stand-in data,
    // excluded from the host boundary timing just as device stats kernel time is).
    std::vector<std::vector<LocalShardStats>> cached_ls(qruns.size());
    for (size_t qi = 0; qi < qruns.size(); ++qi) {
        const auto &r = *qruns[qi].run;
        cached_ls[qi].resize(r.count);
        for (uint32_t row = 0; row < r.count; ++row) {
            uint32_t dtok = (row + 1u < r.count) ? r.drafts[row] : UINT32_MAX;
            compute_local_stats(f, r, row, dtok, qruns[qi].inv_t_p, cached_ls[qi][row]);
        }
    }
    if (qruns.empty()) {
        // Nothing handled; per-run general path would run. For branch mapping only.
        out.trace.status = 0;
        return out;
    }
    // Per-rank host boundary.
    std::array<std::vector<uint32_t>, 3> exchange_calls;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        const double t0 = time_it ? now_ns() : 0.0;
        uint32_t work = 0;
        // row_stats loop: all vrows in one head chunk group for legal bs<=8.
        std::vector<ShardedStats> row_stats(vrows.size());
        for (size_t g0 = 0; g0 < vrows.size();) {
            size_t g1 = g0 + 1u;
            while (g1 < vrows.size() && vrows[g1].chunk_first == vrows[g0].chunk_first) ++g1;
            const uint32_t g_cnt = uint32_t(g1 - g0);
            // Pack h_sp (4x uint32 per row) and h_out (3x float per row), copy in/out.
            std::vector<uint32_t> h_sp(size_t(g_cnt) * 4u);
            std::vector<float> h_out(size_t(g_cnt) * 3u);
            for (uint32_t i = 0; i < g_cnt; ++i) {
                const auto &vr = vrows[g0 + i];
                h_sp[size_t(i) * 4u] = vr.head_row;
                h_sp[size_t(i) * 4u + 1u] = UINT32_MAX;
                h_sp[size_t(i) * 4u + 2u] = vr.draft_tok;
                h_sp[size_t(i) * 4u + 3u] = uint32_t(vr.inv_t_p);
            }
            // Device stats dispatch: values come from fixture local stats.
            for (uint32_t i = 0; i < g_cnt; ++i) {
                const size_t vi = g0 + i;
                uint32_t owner_row = 0;
                for (const auto &qr : qruns) {
                    if (vi >= qr.vrow_base && vi < qr.vrow_base + qr.run->count) {
                        owner_row = uint32_t(vi - qr.vrow_base);
                        break;
                    }
                }
                size_t owner_qi = 0;
                for (size_t qi = 0; qi < qruns.size(); ++qi)
                    if (vi >= qruns[qi].vrow_base && vi < qruns[qi].vrow_base + qruns[qi].run->count) {
                        owner_qi = qi;
                        break;
                    }
                const LocalShardStats &ls = cached_ls[owner_qi][owner_row];
                h_out[size_t(i) * 3u] = ls.max[owner_row][rank];
                h_out[size_t(i) * 3u + 1u] = ls.sum[owner_row][rank];
                h_out[size_t(i) * 3u + 2u] = ls.draft[owner_row][rank];
            }
            // exchange_softmax_stats: 8/12 bytes per row, chunks of 96 bytes.
            exchange_calls[rank].push_back(g_cnt);
            for (uint32_t i = 0; i < g_cnt; ++i) {
                float lm[3], ls[3];
                const size_t vi = g0 + i;
                size_t owner_qi = 0;
                uint32_t owner_row = 0;
                for (size_t qi = 0; qi < qruns.size(); ++qi)
                    if (vi >= qruns[qi].vrow_base && vi < qruns[qi].vrow_base + qruns[qi].run->count) {
                        owner_qi = qi;
                        owner_row = uint32_t(vi - qruns[qi].vrow_base);
                        break;
                    }
                for (uint32_t r = 0; r < 3u; ++r) {
                    const LocalShardStats &all = cached_ls[owner_qi][owner_row];
                    lm[r] = all.max[owner_row][r];
                    ls[r] = all.sum[owner_row][r];
                }
                ShardedStats ps{};
                if (!combine_stats(lm, ls, ps)) {
                    out.trace.status = 9;
                    return out;
                }
                const uint32_t dt = vrows[vi].draft_tok;
                if (dt != UINT32_MAX) {
                    const int owner_d = dt < shard_offset(f.pins.kVocab, 1)
                                            ? 0
                                            : (dt < shard_offset(f.pins.kVocab, 2) ? 1 : 2);
                    ps.draft_logit = cached_ls[owner_qi][owner_row].draft[owner_row][owner_d];
                }
                row_stats[vi] = ps;
                ++work;
            }
            g0 = g1;
        }
        // Acceptance loop per qrun.
        struct ResidualTask {
            uint32_t slot;
            uint32_t head_row;
            uint32_t chunk_first;
            float inv_t_p, max_p, inv_z_p, inv_t_q, max_q, inv_z_q, p_temp, q_temp;
            double u_res;
        };
        struct BonusTask {
            uint32_t slot;
            uint32_t head_row;
            uint32_t chunk_first;
            float inv_t_p, local_max_me;
            int owner;
            float local_target;
        };
        std::vector<ResidualTask> res_tasks;
        std::vector<BonusTask> bonus_tasks;
        std::vector<std::vector<uint32_t>> tokens(qruns.size());
        for (size_t qi = 0; qi < qruns.size(); ++qi) {
            const auto &qr = qruns[qi];
            const auto &r = *qr.run;
            auto &out_tokens = tokens[qi];
            for (uint32_t row = 0; row < r.count; ++row) {
                if (out_tokens.size() >= qr.remaining) break;
                Rng vrng(mix64(r.seed ^ (f.step_id * 0x9e3779b97f4a7c15ULL) ^
                               (uint64_t(r.seq_id) << 32) ^ uint64_t(r.emitted + row) ^
                               0xD1B54A32D192ED03ULL));
                const auto &ps = row_stats[qr.vrow_base + row];
                if (row + 1u < r.count) {
                    const uint32_t d = r.drafts[row];
                    const SparseQ sq = sparse_for(r, row, f.eos);
                    double qd = 0.0;
                    for (uint32_t ci = 0; ci < sq.count; ++ci)
                        if (sq.ids[ci] == d) qd = sq.probs[ci];
                    if (!(qd > 0.0 && qd <= 1.0) || !(ps.sum_v > 0.0)) {
                        out.trace.status = 9;
                        return out;
                    }
                    const double p_d =
                        std::isfinite(ps.draft_logit)
                            ? std::exp(double(ps.draft_logit) * double(qr.inv_t_p) -
                                       double(ps.max_v)) /
                                  ps.sum_v
                            : 0.0;
                    const double u = vrng.uniform01();
                    if (u * qd < p_d) {
                        out_tokens.push_back(d);
                        if (f.eos != 0 && d == f.eos) break;
                        continue;
                    }
                    res_tasks.push_back({r.slot_index, qr.first_head + row, 0, qr.inv_t_p,
                                         ps.max_v, float(1.0 / ps.sum_v), 1.f, 0.f, 1.f, 1.f,
                                         1.f, vrng.uniform01()});
                    break;
                }
                int owner = 0;
                float local_target = 0.f;
                select_owner(ps.w, ps.local_sum, vrng.uniform01(), owner, local_target);
                bonus_tasks.push_back({r.slot_index, qr.first_head + row, 0, qr.inv_t_p,
                                       ps.local_max[rank], owner, local_target});
            }
        }
        // Residual loop host work: pack params, exchange sums (24 floats/call), owner
        // select, pack sample params, exchange samples (4 bytes/entry).
        for (const auto &rt : res_tasks) {
            std::array<float, 3> sums{1.f, 0.f, 0.f};
            exchange_calls[rank].push_back(3);
            float local_target = 0.f;
            int owner = 0;
            select_owner(reinterpret_cast<const double *>(sums.data()),
                         reinterpret_cast<const float *>(sums.data()), rt.u_res, owner,
                         local_target);
            exchange_calls[rank].push_back(1);
            // Device residual sample is modeled as a cheap deterministic token in owner shard.
            const uint32_t tok = uint32_t(shard_offset(f.pins.kVocab, owner) +
                                          (uint32_t(local_target) % shard_size(f.pins.kVocab, owner)));
            // Find owning run token vector and append.
            for (size_t qi = 0; qi < qruns.size(); ++qi)
                if (qruns[qi].run->slot_index == rt.slot) {
                    tokens[qi].push_back(tok);
                    break;
                }
            ++work;
        }
        // Bonus loop.
        for (const auto &bt : bonus_tasks) {
            exchange_calls[rank].push_back(1);
            const uint32_t tok = uint32_t(shard_offset(f.pins.kVocab, bt.owner) +
                                          (uint32_t(bt.local_target) %
                                           shard_size(f.pins.kVocab, bt.owner)));
            for (size_t qi = 0; qi < qruns.size(); ++qi)
                if (qruns[qi].run->slot_index == bt.slot) {
                    tokens[qi].push_back(tok);
                    break;
                }
            ++work;
        }
        if (rank == 0) {
            out.work_units = work;
            out.trace.total_work = work;
            // Assemble per-run traces from tokens computed above.
            for (size_t qi = 0; qi < qruns.size(); ++qi) {
                RunTrace tr{};
                const auto &r = *qruns[qi].run;
                tr.status = 0;
                tr.emitted_out = r.emitted + uint32_t(tokens[qi].size());
                tr.valid_rows = std::max<uint32_t>(
                    1u, std::min<uint32_t>(r.count, uint32_t(tokens[qi].size())));
                tr.processed_out = r.processed + tr.valid_rows;
                tr.finished = false;
                for (uint32_t tok : tokens[qi])
                    if (f.eos && tok == f.eos) tr.finished = true;
                tr.pending_draft_count = 0;
                tr.pending_q_deterministic = false;
                tr.pending_q_probs_size = 0;
                tr.pending_q_sharded_count = 0;
                tr.pending_q_sparse_count = 0;
                tr.history_tail = {50000u, 50001u, 50002u, 50003u};
                for (uint32_t tok : tokens[qi]) tr.history_tail.push_back(tok);
                out.trace.runs.push_back(tr);
            }
        }
        out.rank_ns[rank] = time_it ? (now_ns() - t0 + prep_ns) : 0.0;
    }
    out.geometry_ok = true;
    for (uint32_t rank = 1; rank < 3u; ++rank)
        if (exchange_calls[rank] != exchange_calls[0]) out.geometry_ok = false;
    out.exchange_ok = out.geometry_ok;
    (void)candidate;
    return out;
}

// Small branch simulators for greedy multi/single and one-hot.
struct SimpleResult {
    RunTrace trace;
    double rank_ns[3]{};
    bool exchange_ok = true;
    bool geometry_ok = true;
    uint32_t work_units = 0;
};

SimpleResult run_greedy_multi(BatchFixture &f, bool candidate, bool time_it) {
    SimpleResult out;
    (void)candidate;
    std::array<double, 3> ns{};
    std::array<std::vector<uint32_t>, 3> calls;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        const double t0 = time_it ? now_ns() : 0.0;
        uint32_t work = 0;
        // prepare: argmax scores/tokens provided by fixture; inline_pick_batch all rows.
        for (size_t run_i = 0; run_i < f.runs.size(); ++run_i) {
            const auto &r = f.runs[run_i];
            std::vector<uint32_t> target(r.count);
            std::vector<uint32_t> drafts(r.count, UINT32_MAX);
            for (uint32_t row = 0; row < r.count; ++row) {
                const auto &logits = row_logits(f, r, row);
                uint32_t best = 0;
                float bv = logits[0];
                for (uint32_t t = 1; t < f.pins.kVocab; ++t)
                    if (logits[t] > bv) {
                        bv = logits[t];
                        best = t;
                    }
                target[row] = best;
                if (row + 1u < r.count) drafts[row] = r.drafts[row];
                ++work;
            }
            // inline_pick_batch chunks of kInlinePicks (16).
            std::vector<uint32_t> picks(r.count);
            for (uint32_t off = 0; off < r.count; off += f.pins.kInlinePicks) {
                const uint32_t n = std::min(f.pins.kInlinePicks, r.count - off);
                std::array<uint8_t, 96> ex{};
                require(n * f.pins.kPickBytes <= ex.size(), "pick packet");
                calls[rank].push_back(n);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t tok = target[off + i];
                    const float score = row_logits(f, r, off + i)[tok];
                    std::memcpy(ex.data() + i * f.pins.kPickBytes, &score, 4);
                    const uint32_t local = tok - shard_offset(f.pins.kVocab, rank);
                    ex[i * f.pins.kPickBytes + 4] = uint8_t(local & 0xff);
                    ex[i * f.pins.kPickBytes + 5] = uint8_t((local >> 8) & 0xff);
                }
                for (uint32_t i = 0; i < n; ++i) picks[off + i] = target[off + i];
            }
            // greedy_commit_count.
            uint32_t remaining = r.max_tokens ? (r.max_tokens > r.emitted ? r.max_tokens - r.emitted : 0u)
                                              : UINT32_MAX;
            uint32_t accepted = 0;
            for (uint32_t row = 0; row < r.count && row < remaining; ++row) {
                if ((f.eos && picks[row] == f.eos) || (row + 1u < r.count && picks[row] != drafts[row])) {
                    accepted = row + 1u;
                    break;
                }
                accepted = row + 1u;
            }
            if (run_i == 0) {
                out.trace.valid_rows = accepted;
                out.trace.emitted_out = r.emitted + accepted;
                out.trace.processed_out = r.processed + accepted;
                out.trace.finished = false;
                for (uint32_t i = 0; i < accepted; ++i)
                    if (f.eos && picks[i] == f.eos) out.trace.finished = true;
                out.trace.history_tail = {50000u, 50001u, 50002u, 50003u};
                for (uint32_t i = 0; i < accepted; ++i) out.trace.history_tail.push_back(picks[i]);
            }
        }
        out.work_units += work;
        ns[rank] = time_it ? (now_ns() - t0) : 0.0;
    }
    for (uint32_t rank = 0; rank < 3u; ++rank) out.rank_ns[rank] = ns[rank];
    for (uint32_t rank = 1; rank < 3u; ++rank)
        if (calls[rank] != calls[0]) out.geometry_ok = false;
    out.exchange_ok = out.geometry_ok;
    return out;
}

SimpleResult run_greedy_single(BatchFixture &f, bool candidate, bool time_it) {
    SimpleResult out;
    (void)candidate;
    std::array<double, 3> ns{};
    std::array<std::vector<uint32_t>, 3> calls;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        const double t0 = time_it ? now_ns() : 0.0;
        uint32_t work = 0;
        const auto &r = f.runs.front();
        std::vector<uint32_t> target(r.count);
        for (uint32_t row = 0; row < r.count; ++row) {
            const auto &logits = row_logits(f, r, row);
            uint32_t best = 0;
            float bv = logits[0];
            for (uint32_t t = 1; t < f.pins.kVocab; ++t)
                if (logits[t] > bv) {
                    bv = logits[t];
                    best = t;
                }
            target[row] = best;
            ++work;
        }
        uint32_t remaining = r.max_tokens ? (r.max_tokens > r.emitted ? r.max_tokens - r.emitted : 0u)
                                          : UINT32_MAX;
        const uint32_t limit = std::min(r.count, remaining);
        std::vector<uint32_t> emitted;
        for (uint32_t off = 0; off < limit; off += f.pins.kInlinePicks) {
            const uint32_t n = std::min(f.pins.kInlinePicks, limit - off);
            calls[rank].push_back(n);
            for (uint32_t i = 0; i < n; ++i) emitted.push_back(target[off + i]);
            bool stop = false;
            for (uint32_t rr = off; rr < off + n; ++rr) {
                if ((rr + 1u < r.count && emitted[rr] != r.drafts[rr]) ||
                    (f.eos && emitted[rr] == f.eos)) {
                    emitted.resize(rr + 1u);
                    stop = true;
                    break;
                }
            }
            if (stop) break;
        }
        out.trace.valid_rows = uint32_t(emitted.size());
        out.trace.emitted_out = r.emitted + uint32_t(emitted.size());
        out.trace.processed_out = r.processed + uint32_t(emitted.size());
        out.trace.history_tail = {50000u, 50001u, 50002u, 50003u};
        for (uint32_t tok : emitted) out.trace.history_tail.push_back(tok);
        out.work_units += work;
        ns[rank] = time_it ? (now_ns() - t0) : 0.0;
    }
    for (uint32_t rank = 0; rank < 3u; ++rank) out.rank_ns[rank] = ns[rank];
    for (uint32_t rank = 1; rank < 3u; ++rank)
        if (calls[rank] != calls[0]) out.geometry_ok = false;
    out.exchange_ok = out.geometry_ok;
    return out;
}

SimpleResult run_one_hot(BatchFixture &f, bool candidate, bool time_it) {
    SimpleResult out;
    (void)candidate;
    std::array<double, 3> ns{};
    std::array<std::vector<uint32_t>, 3> calls;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        const double t0 = time_it ? now_ns() : 0.0;
        uint32_t work = 0;
        const auto &r = f.runs.front();
        const uint32_t count = r.count;
        const uint32_t remaining = r.max_tokens ? (r.max_tokens > r.emitted ? r.max_tokens - r.emitted : 0u)
                                                : UINT32_MAX;
        std::vector<uint32_t> emitted;
        std::vector<double> probs;
        for (uint32_t i = 0; i < count && i < remaining; ++i) {
            // projection.sample -> sample_row filtered: gather + build + sample + agree.
            const auto &logits = row_logits(f, r, i);
            const SampleParamsView sp = sample_view(r);
            build_distribution(logits.data(), int(f.pins.kVocab), sp.temperature, sp.top_k, sp.top_p,
                               probs);
            ++work;
            Rng rng(mix64(mix64(r.seed ^ f.step_id) ^ (uint64_t(r.seq_id) << 32) ^
                          (r.emitted + i)));
            uint32_t tok = sample_distribution(probs, rng);
            calls[rank].push_back(1);
            emitted.push_back(tok);
            if (i + 1u == count || tok != r.drafts[i] || (f.eos && tok == f.eos)) break;
        }
        out.trace.valid_rows = uint32_t(emitted.size());
        out.trace.emitted_out = r.emitted + uint32_t(emitted.size());
        out.trace.processed_out = r.processed + uint32_t(emitted.size());
        out.trace.history_tail = {50000u, 50001u, 50002u, 50003u};
        for (uint32_t tok : emitted) out.trace.history_tail.push_back(tok);
        out.work_units += work;
        ns[rank] = time_it ? (now_ns() - t0) : 0.0;
    }
    for (uint32_t rank = 0; rank < 3u; ++rank) out.rank_ns[rank] = ns[rank];
    for (uint32_t rank = 1; rank < 3u; ++rank)
        if (calls[rank] != calls[0]) out.geometry_ok = false;
    out.exchange_ok = out.geometry_ok;
    return out;
}

// Generic batch wrapper for general/cyclic path: runs per slot sequentially.
struct GeneralBatchResult {
    BatchTrace trace;
    double rank_ns[3]{};
    uint32_t work_units = 0;
    uint32_t skipped_rows = 0;
};

GeneralBatchResult run_general_batch(BatchFixture &f, bool candidate, bool use_sparse,
                                     bool dense_prebuild, bool time_it,
                                     const std::array<std::array<int, 3>, 3> &links) {
    GeneralBatchResult out;
    std::array<double, 3> ns{};
    uint32_t work = 0, skipped = 0;
    for (const auto &r : f.runs) {
        GeneralResult gr = run_general_run(f, r, candidate, use_sparse, dense_prebuild, time_it,
                                           links);
        out.trace.runs.push_back(gr.trace);
        for (uint32_t rank = 0; rank < 3u; ++rank) ns[rank] += gr.rank_ns[rank];
        work += gr.work_units;
        skipped += gr.skipped_rows;
        if (!gr.exchange_ok) out.trace.exchange_ok = false;
        if (!gr.packet_geometry_ok) out.trace.packet_geometry_ok = false;
    }
    for (uint32_t rank = 0; rank < 3u; ++rank) out.rank_ns[rank] = ns[rank];
    out.work_units = work;
    out.skipped_rows = skipped;
    out.trace.total_work = work;
    return out;
}

struct CellSpec {
    std::string branch;
    int bs = 1;
    int depth = 8;
    std::string pattern = "full";
    bool filtered = false;
    bool forced_bs8 = false;
};

BatchFixture make_fixture(const Pins &pins, const CellSpec &cell, uint32_t step_id = 1) {
    BatchFixture f;
    f.pins = pins;
    f.step_id = step_id;
    f.eos = 1;
    f.filtered = cell.filtered;
    f.cyclic = (cell.branch == "L-cyc");
    f.fabric = true;
    for (int s = 0; s < cell.bs; ++s) {
        RunSpec r{};
        r.slot_index = uint32_t(s);
        r.seq_id = uint32_t(s + 1);
        r.depth = uint32_t(cell.depth);
        r.emitted = 10u + uint32_t(s);
        r.processed = 409600u + uint32_t(s) * 97u;
        r.seed = 0x123456789abcdef0ULL + uint64_t(s) * 0x9e3779b97f4a7c15ULL;
        r.filtered = cell.filtered;
        r.has_sharded_q = !cell.filtered;
        r.has_sparse_q = true;
        r.dense_q = false;
        r.pending_q_sharded_count = uint32_t(cell.depth);
        set_pattern(f, r, cell.pattern);
        f.runs.push_back(r);
    }
    if (cell.branch == "L-qdefer") ensure_q_logits(f);
    return f;
}

std::array<std::array<int, 3>, 3> make_links(int perm) {
    std::array<std::array<int, 3>, 3> l{};
    if (perm == 0) {
        l = {{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}}};
    } else if (perm == 1) {
        l = {{{0, 2, 1}, {1, 0, 2}, {2, 1, 0}}};
    } else {
        l = {{{0, 1, 2}, {1, 0, 2}, {2, 1, 0}}};
    }
    return l;
}

struct Checker {
    int failures = 0;
    int passes = 0;
    void check(bool ok, const char *name) {
        if (ok) {
            ++passes;
            std::printf("CHECK name=%s status=PASS\n", name);
        } else {
            ++failures;
            std::printf("CHECK name=%s status=FAIL\n", name);
        }
    }
    void control(bool failed_as_expected, const char *name) {
        if (failed_as_expected) {
            ++passes;
            std::printf("CONTROL name=%s status=FAIL_EXPECTED\n", name);
        } else {
            ++failures;
            std::printf("CONTROL name=%s status=UNEXPECTED_SURVIVAL\n", name);
        }
    }
};

bool trace_equal(const BatchTrace &a, const BatchTrace &b) { return a == b; }

void correctness_suite(const Pins &pins, Checker &ck) {
    const std::array<std::array<int, 3>, 3> links = make_links(0);
    // Legal shapes and patterns: baseline vs candidate state, RNG records, exchanges.
    const char *patterns[] = {"full", "first", "middle", "last", "eos_first", "eos_middle",
                              "eos_last", "clip"};
    const int bs_list[] = {1, 2, 3, 8};
    for (int bs : bs_list) {
        for (const char *pat : patterns) {
            for (int filtered = 0; filtered < 2; ++filtered) {
                CellSpec cell{"L-cyc", bs, 8, pat, filtered != 0, bs == 8};
                BatchFixture f = make_fixture(pins, cell, 7);
                bool use_sparse = true;
                auto base = run_general_batch(f, false, use_sparse, false, false, links);
                auto cand = run_general_batch(f, true, use_sparse, false, false, links);
                char name[160];
                std::snprintf(name, sizeof(name), "L-cyc_bs%d_%s_%s", bs, pat,
                              filtered ? "filtered" : "unfiltered");
                const bool ok = trace_equal(base.trace, cand.trace) && base.trace.exchange_ok &&
                                cand.trace.exchange_ok && base.trace.packet_geometry_ok &&
                                cand.trace.packet_geometry_ok;
                ck.check(ok, name);
            }
        }
    }
    // Sharded unfiltered branch, all legal shapes/patterns.
    for (int bs : bs_list) {
        for (const char *pat : patterns) {
            CellSpec cell{"S", bs, 8, pat, false, bs == 8};
            BatchFixture f = make_fixture(pins, cell, 9);
            auto base = run_sharded_batch(f, false, false);
            auto cand = run_sharded_batch(f, true, false);
            char name[160];
            std::snprintf(name, sizeof(name), "S_bs%d_%s", bs, pat);
            const bool ok = trace_equal(base.trace, cand.trace) && base.exchange_ok &&
                            cand.exchange_ok && base.geometry_ok && cand.geometry_ok;
            ck.check(ok, name);
        }
    }
    // Greedy multi/single and one-hot already short-circuited branches.
    for (int bs : bs_list) {
        for (const char *pat : {"full", "first", "middle", "last"}) {
            CellSpec cell{"G-multi", bs, 8, pat, false, bs == 8};
            BatchFixture f = make_fixture(pins, cell, 11);
            auto base = run_greedy_multi(f, false, false);
            auto cand = run_greedy_multi(f, true, false);
            char name[160];
            std::snprintf(name, sizeof(name), "G-multi_bs%d_%s", bs, pat);
            ck.check(base.trace == cand.trace && base.exchange_ok && cand.exchange_ok &&
                         base.geometry_ok && cand.geometry_ok,
                     name);
        }
    }
    for (const char *pat : {"full", "first", "middle", "last"}) {
        CellSpec cell{"G-single", 1, 8, pat, false, false};
        BatchFixture f = make_fixture(pins, cell, 12);
        auto base = run_greedy_single(f, false, false);
        auto cand = run_greedy_single(f, true, false);
        char name[160];
        std::snprintf(name, sizeof(name), "G-single_%s", pat);
        ck.check(base.trace == cand.trace && base.exchange_ok && cand.exchange_ok &&
                     base.geometry_ok && cand.geometry_ok,
                 name);
    }
    for (const char *pat : {"full", "first", "middle", "last"}) {
        CellSpec cell{"O", 1, 8, pat, true, false};
        BatchFixture f = make_fixture(pins, cell, 13);
        auto base = run_one_hot(f, false, false);
        auto cand = run_one_hot(f, true, false);
        char name[160];
        std::snprintf(name, sizeof(name), "O_%s", pat);
        ck.check(base.trace == cand.trace && base.exchange_ok && cand.exchange_ok &&
                     base.geometry_ok && cand.geometry_ok,
                 name);
    }
    // Partial offers: unequal depths across slots, mixed rejection/EOS positions.
    {
        BatchFixture f;
        f.pins = pins;
        f.step_id = 21;
        f.eos = 1;
        f.filtered = false;
        f.cyclic = true;
        const int depths[] = {1, 3, 6, 8, 2, 5, 7, 4};
        const char *pats[] = {"full", "first", "middle", "last", "eos_middle", "clip", "first",
                              "eos_last"};
        for (int s = 0; s < 8; ++s) {
            RunSpec r{};
            r.slot_index = uint32_t(s);
            r.seq_id = uint32_t(s + 1);
            r.depth = uint32_t(depths[s]);
            r.emitted = 20u + uint32_t(s);
            r.processed = 1000u + uint32_t(s) * 13u;
            r.seed = 0xabcdef0123456789ULL + uint64_t(s) * 0x94d049bb133111ebULL;
            r.has_sharded_q = true;
            r.has_sparse_q = true;
            r.pending_q_sharded_count = uint32_t(depths[s]);
            set_pattern(f, r, pats[s]);
            f.runs.push_back(r);
        }
        auto base = run_general_batch(f, false, true, false, false, links);
        auto cand = run_general_batch(f, true, true, false, false, links);
        ck.check(trace_equal(base.trace, cand.trace) && base.trace.exchange_ok &&
                     cand.trace.exchange_ok,
                 "partial_offers_unequal_depths_mixed_patterns");
    }
    // Cancellation mixed with decode slots.
    {
        BatchFixture f = make_fixture(pins, {"L-cyc", 2, 4, "full", false, false}, 22);
        f.runs[0].cancel = true;
        set_pattern(f, f.runs[0], "cancel");
        set_pattern(f, f.runs[1], "middle");
        auto base = run_general_batch(f, false, true, false, false, links);
        auto cand = run_general_batch(f, true, true, false, false, links);
        ck.check(trace_equal(base.trace, cand.trace) && base.trace.exchange_ok &&
                     cand.trace.exchange_ok,
                 "cancellation_mixed_slot");
    }
    // Dense-q fallback prebuild (forced hybrid/overflow-like branch).
    {
        CellSpec cell{"L-qdefer", 1, 8, "middle", false, false};
        BatchFixture f = make_fixture(pins, cell, 23);
        for (auto &r : f.runs) {
            r.has_sparse_q = false;
            r.dense_q = true;
            r.has_sharded_q = true;
            r.pending_q_sharded_count = r.count - 1u;
        }
        auto base = run_general_batch(f, false, false, true, false, links);
        auto cand = run_general_batch(f, true, false, true, false, links);
        ck.check(trace_equal(base.trace, cand.trace) && base.trace.exchange_ok &&
                     cand.trace.exchange_ok && cand.work_units < base.work_units,
                 "L-qdefer_dense_prebuild_first_middle");
    }
    // Adversarial cross-rank link permutations.
    for (int perm = 0; perm < 3; ++perm) {
        CellSpec cell{"L-cyc", 3, 8, "middle", false, false};
        BatchFixture f = make_fixture(pins, cell, 31);
        auto base = run_general_batch(f, false, true, false, false, make_links(perm));
        auto cand = run_general_batch(f, true, true, false, false, make_links(perm));
        char name[160];
        std::snprintf(name, sizeof(name), "adversarial_peer_links_perm%d", perm);
        ck.check(trace_equal(base.trace, cand.trace) && base.trace.exchange_ok &&
                     cand.trace.exchange_ok,
                 name);
    }
    // Adversarial invalid draft token after rejection (unreachable row) and before rejection.
    for (int pos = 0; pos < 2; ++pos) {
        BatchFixture f = make_fixture(pins, {"L-cyc", 1, 8, "middle", false, false}, 32);
        RunSpec &r = f.runs[0];
        if (pos == 0) {
            r.drafts[r.reject_at] = uint32_t(pins.kVocab) + 3u;
            set_pattern(f, r, "first");
            r.drafts[r.reject_at] = uint32_t(pins.kVocab) + 3u;
        } else {
            r.drafts[r.count - 2u] = uint32_t(pins.kVocab) + 3u;
            set_pattern(f, r, "full");
            r.drafts[r.count - 2u] = uint32_t(pins.kVocab) + 3u;
        }
        auto base = run_general_batch(f, false, true, false, false, links);
        auto cand = run_general_batch(f, true, true, false, false, links);
        char name[160];
        std::snprintf(name, sizeof(name), "adversarial_invalid_draft_case%d", pos);
        ck.check(trace_equal(base.trace, cand.trace) && base.trace.exchange_ok &&
                     cand.trace.exchange_ok && base.trace.runs[0].status == 9 &&
                     cand.trace.runs[0].status == 9,
                 name);
    }
    // Built-in negative controls: deliberate mutations must be detected.
    {
        BatchFixture f = make_fixture(pins, {"L-cyc", 1, 8, "first", false, false}, 41);
        auto base = run_general_batch(f, false, true, false, false, links);
        auto cand = run_general_batch(f, true, true, false, false, links);
        BatchTrace bad = cand.trace;
        if (!bad.runs.empty() && !bad.runs[0].history_tail.empty())
            bad.runs[0].history_tail[0] ^= 1u;
        ck.control(!trace_equal(base.trace, bad), "mutation_token_state");
    }
    {
        CellSpec cell{"L-cyc", 1, 8, "first", false, false};
        BatchFixture f = make_fixture(pins, cell, 42);
        ExchangeLog log;
        log.call(0, 24);
        log.call(1, 24);
        log.call(2, 24);
        log.finish();
        ck.control(!log.early_return, "mutation_early_peer_return_detected");
        ExchangeLog bad;
        bad.call(0, 24);
        bad.call(1, 24);
        bad.finish();
        ck.control(bad.early_return && !bad.geometry_ok,
                   "mutation_early_peer_return_case_detected");
    }
    {
        // Source extraction mutation control: a changed constant must not match extraction.
        ck.control(pins.kVocab == 129280u && pins.kInlinePicks == 16u &&
                       pins.kMaxBatchLogitsRows == 20u,
                   "source_extracted_constants_match");
    }
}

struct TimeCell {
    std::string branch;
    int bs = 1;
    int depth = 8;
    std::string pattern = "full";
    bool filtered = false;
};

struct TimeRow {
    std::string branch;
    int bs = 1;
    int depth = 8;
    int count = 9;
    std::string pattern;
    bool filtered = false;
    uint32_t pairs = 0;
    double base_med_us = 0, base_q25_us = 0, base_q75_us = 0;
    double cand_med_us = 0, cand_q25_us = 0, cand_q75_us = 0;
    double saved_med_us = 0, saved_q25_us = 0, saved_q75_us = 0;
    uint32_t slower_pairs = 0;
    double ratio = 0;
    double base_sum_us = 0, cand_sum_us = 0;
    uint32_t base_work = 0, cand_work = 0;
    bool state_equal = false, exchanges_ok = false, geometry_ok = false;
};

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2u) return v[n / 2u];
    return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}
double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1u, size_t(std::ceil(double(v.size()) * q)) - 1u);
    return v[idx];
}

struct ArmOut {
    double ns[3]{};
    bool ok = true;
    bool geom = true;
    uint32_t work = 0;
    BatchTrace trace;
};

TimeRow run_timing_cell(const Pins &pins, const TimeCell &cell, uint32_t pairs) {
    TimeRow row;
    row.branch = cell.branch;
    row.bs = cell.bs;
    row.depth = cell.depth;
    row.count = cell.depth + 1;
    row.pattern = cell.pattern;
    row.filtered = cell.filtered;
    row.pairs = pairs;
    CellSpec spec{cell.branch, cell.bs, cell.depth, cell.pattern, cell.filtered, cell.bs == 8};
    BatchFixture f = make_fixture(pins, spec, 101);
    const auto links = make_links(0);
    std::vector<double> base_crit, cand_crit, base_sum, cand_sum, saved_crit, ratios;
    bool all_state_equal = true, all_exchanges_ok = true, all_geometry_ok = true;
    for (uint32_t pair = 0; pair < pairs; ++pair) {
        const bool cand_first = (pair & 1u) != 0;
        auto run_one = [&](bool candidate) {
            ArmOut out;
            if (cell.branch == "L-cyc" || cell.branch == "L-seq" || cell.branch == "L-qdefer") {
                auto r = run_general_batch(f, candidate, cell.branch != "L-qdefer",
                                           cell.branch == "L-qdefer", true, links);
                for (int i = 0; i < 3; ++i) out.ns[i] = r.rank_ns[i];
                out.ok = r.trace.exchange_ok;
                out.geom = r.trace.packet_geometry_ok;
                out.work = r.work_units;
                out.trace = r.trace;
            } else if (cell.branch == "S") {
                auto r = run_sharded_batch(f, candidate, true);
                for (int i = 0; i < 3; ++i) out.ns[i] = r.rank_ns[i];
                out.ok = r.exchange_ok;
                out.geom = r.geometry_ok;
                out.work = r.work_units;
                out.trace = r.trace;
            } else if (cell.branch == "G-multi") {
                auto r = run_greedy_multi(f, candidate, true);
                for (int i = 0; i < 3; ++i) out.ns[i] = r.rank_ns[i];
                out.ok = r.exchange_ok;
                out.geom = r.geometry_ok;
                out.work = r.work_units;
                out.trace.runs.push_back(r.trace);
            } else if (cell.branch == "G-single") {
                auto r = run_greedy_single(f, candidate, true);
                for (int i = 0; i < 3; ++i) out.ns[i] = r.rank_ns[i];
                out.ok = r.exchange_ok;
                out.geom = r.geometry_ok;
                out.work = r.work_units;
                out.trace.runs.push_back(r.trace);
            } else {
                auto r = run_one_hot(f, candidate, true);
                for (int i = 0; i < 3; ++i) out.ns[i] = r.rank_ns[i];
                out.ok = r.exchange_ok;
                out.geom = r.geometry_ok;
                out.work = r.work_units;
                out.trace.runs.push_back(r.trace);
            }
            return out;
        };
        ArmOut base, cand;
        if (cand_first) {
            cand = run_one(true);
            base = run_one(false);
        } else {
            base = run_one(false);
            cand = run_one(true);
        }
        const double bc = std::max({base.ns[0], base.ns[1], base.ns[2]});
        const double cc = std::max({cand.ns[0], cand.ns[1], cand.ns[2]});
        base_crit.push_back(bc);
        cand_crit.push_back(cc);
        base_sum.push_back(base.ns[0] + base.ns[1] + base.ns[2]);
        cand_sum.push_back(cand.ns[0] + cand.ns[1] + cand.ns[2]);
        saved_crit.push_back(bc - cc);
        ratios.push_back(bc > 0 ? cc / bc : 1.0);
        row.base_work = base.work;
        row.cand_work = cand.work;
        if (!(base.trace == cand.trace)) all_state_equal = false;
        if (!(base.ok && cand.ok)) all_exchanges_ok = false;
        if (!(base.geom && cand.geom)) all_geometry_ok = false;
    }
    row.base_med_us = median(base_crit) / 1000.0;
    row.base_q25_us = quantile(base_crit, 0.25) / 1000.0;
    row.base_q75_us = quantile(base_crit, 0.75) / 1000.0;
    row.cand_med_us = median(cand_crit) / 1000.0;
    row.cand_q25_us = quantile(cand_crit, 0.25) / 1000.0;
    row.cand_q75_us = quantile(cand_crit, 0.75) / 1000.0;
    row.saved_med_us = median(saved_crit) / 1000.0;
    row.saved_q25_us = quantile(saved_crit, 0.25) / 1000.0;
    row.saved_q75_us = quantile(saved_crit, 0.75) / 1000.0;
    row.slower_pairs = uint32_t(std::count_if(saved_crit.begin(), saved_crit.end(),
                                              [](double s) { return s < 0.0; }));
    row.ratio = median(ratios);
    row.base_sum_us = median(base_sum) / 1000.0;
    row.cand_sum_us = median(cand_sum) / 1000.0;
    row.state_equal = all_state_equal;
    row.exchanges_ok = all_exchanges_ok;
    row.geometry_ok = all_geometry_ok;
    return row;
}

void print_time_row(const TimeRow &r) {
    std::printf("%s,%d,%d,%d,%s,%d,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%.4f,"
                "%.3f,%.3f,%u,%u,%d,%d,%d\n",
                r.branch.c_str(), r.bs, r.depth, r.count, r.pattern.c_str(), r.filtered ? 1 : 0,
                r.pairs, r.base_med_us, r.base_q25_us, r.base_q75_us, r.cand_med_us,
                r.cand_q25_us, r.cand_q75_us, r.saved_med_us, r.saved_q25_us, r.saved_q75_us,
                r.slower_pairs, r.ratio, r.base_sum_us, r.cand_sum_us, r.base_work, r.cand_work,
                r.state_equal ? 1 : 0, r.exchanges_ok ? 1 : 0, r.geometry_ok ? 1 : 0);
}

}  // namespace

int main(int argc, char **argv) {
    std::string vroot, y20;
    std::string mode = "all";
    uint32_t pairs = 15;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--v" && i + 1 < argc) vroot = argv[++i];
        else if (a == "--y20" && i + 1 < argc) y20 = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--pairs" && i + 1 < argc) pairs = uint32_t(std::atoi(argv[++i]));
        else fail("usage: d248 --v VROOT --y20 Y20CAND [--mode check|time|all] [--pairs N]");
    }
    if (vroot.empty() || y20.empty()) fail("missing --v/--y20");
    const Pins pins = load_pins(vroot, y20);
    std::printf("# D248 source-extracted dependency witness\n");
    std::printf("PINS kVocab=%u kMaxRows=%u kAttnBatchRows=%u kGatherBytes=%u "
                "kMaxBatchLogitsRows=%u kSpecBatchRows=%u kMaxDraftBlock=%u kDspine2Block=%u "
                "kSpecQSlabRows=%u kMaxShardedRuns=%u kMaxShardedRows=%u kInlinePicks=%u "
                "kPickBytes=%u kRdmaInlineMaxBytes=%u kWorld=%u kHeadChunkRows=%u "
                "kIndexLogitsBytes=%u spec_max_active=%u spec_multi_k=%u dspine2_k=%u "
                "suffix_limit=%u adaptive=%d dspine2_min_cum_prob=%.2f\n",
                pins.kVocab, pins.kMaxRows, pins.kAttnBatchRows, pins.kGatherBytes,
                pins.kMaxBatchLogitsRows, pins.kSpecBatchRows, pins.kMaxDraftBlock,
                pins.kDspine2Block, pins.kSpecQSlabRows, pins.kMaxShardedRuns,
                pins.kMaxShardedRows, pins.kInlinePicks, pins.kPickBytes,
                pins.kRdmaInlineMaxBytes, pins.kWorld, pins.kHeadChunkRows,
                pins.kIndexLogitsBytes, pins.kSpecMaxActive, pins.kSpecMultiK, pins.kDspine2K,
                pins.kSuffixLimit, pins.kAdaptive ? 1 : 0, pins.kDspine2MinCumProb);
    std::printf("BRANCH_MAP "
                "G-multi=baseline_short_circuits_greedy_commit_count;prepare_exchange_all_rows;"
                "G-single=baseline_short_circuits_chunk;verify_one_hot=baseline_short_circuits_row;"
                "S=row_stats_all_rows_one_chunk_then_acceptance_break;"
                "L-seq=sequential_loop_breaks_at_stop;"
                "L-cyc=owned_rows_precomputed_before_exchange_candidate_local_skip;"
                "L-qdefer=fallback_q_prebuild_candidate_defers_build_keeps_gathers;"
                "cancel/rollback/EOS/partial_offers/state=unchanged_side_effects\n");

    Checker ck;
    if (mode == "check" || mode == "all") correctness_suite(pins, ck);

    std::vector<TimeRow> rows;
    if (mode == "time" || mode == "all") {
        std::printf("TIMING_CSV branch,bs,depth,count,pattern,filtered,pairs,base_crit_med_us,"
                    "base_crit_q25_us,base_crit_q75_us,cand_crit_med_us,cand_crit_q25_us,"
                    "cand_crit_q75_us,paired_crit_med_saved_us,paired_crit_q25_saved_us,"
                    "paired_crit_q75_saved_us,slower_pairs,paired_crit_med_ratio,base_sum_med_us,"
                    "cand_sum_med_us,base_work_units,cand_work_units,state_equal,exchanges_ok,"
                    "geometry_ok\n");
        const char *pats[] = {"full", "first", "middle", "last"};
        const int bs_list[] = {1, 2, 3, 8};
        auto add = [&](const std::string &branch, int bs, int depth, const std::string &pat,
                       bool filtered) {
            TimeCell c{branch, bs, depth, pat, filtered};
            rows.push_back(run_timing_cell(pins, c, pairs));
            print_time_row(rows.back());
        };
        for (int bs : bs_list)
            for (const char *pat : pats) add("L-cyc", bs, 8, pat, false);
        for (const char *pat : pats) add("L-cyc", 1, 8, pat, true);
        for (int bs : bs_list)
            for (const char *pat : pats) add("S", bs, 8, pat, false);
        for (int bs : bs_list)
            for (const char *pat : pats) add("G-multi", bs, 8, pat, false);
        for (const char *pat : pats) add("G-single", 1, 8, pat, false);
        for (const char *pat : pats) add("O", 1, 8, pat, true);
        for (int bs : bs_list)
            for (const char *pat : pats) add("L-seq", bs, 8, pat, false);
        for (const char *pat : pats) add("L-qdefer", 1, 8, pat, false);
        // Partial offers where rank row split is uneven (g=4, g=7).
        for (int depth : {3, 6})
            for (const char *pat : pats) add("L-cyc", 1, depth, pat, false);
        std::printf("TIMING_ROWS total=%zu pairs=%u\n", rows.size(), pairs);
    }

    // Per-cell verdict: reduction requires positive paired q25 saved and ratio < 0.99
    // on critical path, with state/exchange/geometry equal.
    int reduced_cells = 0, no_reduction_cells = 0, invalid_cells = 0;
    for (const auto &r : rows) {
        bool valid = r.state_equal && r.exchanges_ok && r.geometry_ok;
        bool reduced = valid && r.cand_work < r.base_work && r.saved_q25_us > 0.0 &&
                       r.saved_med_us > 0.0 && r.ratio < 0.99;
        if (!valid) ++invalid_cells;
        else if (reduced) ++reduced_cells;
        else ++no_reduction_cells;
        std::printf("VERDICT branch=%s bs=%d depth=%d count=%d pattern=%s filtered=%d "
                    "state_equal=%d exchanges_ok=%d geometry_ok=%d saved_med_us=%.3f "
                    "saved_q25_us=%.3f ratio=%.4f work_base=%u work_cand=%u disposition=%s\n",
                    r.branch.c_str(), r.bs, r.depth, r.count, r.pattern.c_str(),
                    r.filtered ? 1 : 0, r.state_equal ? 1 : 0, r.exchanges_ok ? 1 : 0,
                    r.geometry_ok ? 1 : 0, r.saved_med_us, r.saved_q25_us, r.ratio,
                    r.base_work, r.cand_work,
                    !valid ? "INVALID" : (reduced ? "REDUCED" : "NO_REDUCTION"));
    }
    const bool required_reject_fail =
        invalid_cells > 0 || no_reduction_cells > 0 || ck.failures > 0;
    std::printf("SUMMARY checks_passed=%d checks_failed=%d timing_cells=%zu reduced=%d "
                "no_reduction=%d invalid=%d\n",
                ck.passes, ck.failures, rows.size(), reduced_cells, no_reduction_cells,
                invalid_cells);
    std::printf("CHECKS failures=%d; RESULT: %s\n", ck.failures,
                required_reject_fail ? "REJECT" : "PASS");
    return ck.failures == 0 ? 0 : 1;
}
