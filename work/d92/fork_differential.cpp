// fork_differential.cpp — host CPU differential harness for single_fork_plan.hpp
// and reference-v8 linear speculative paths.
//
// Structural model: production types/constants/geometry (SeqState, RowPlan,
// SpecPages, TokenHistory, eng_hist, comp_state shape, pages/ring windows,
// route_topk_ref, MoeBucket).  KV payloads are deterministic 64-bit digests
// per layer (host model, not FP8/FP32 GPU kernel math).  No hardware speed is
// inferred.  Build/run commands and results are recorded in REPORT.md.
#include "runtime_internal.hpp"
#include "single_fork_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::sfv;

namespace {

// ---------------------------------------------------------------------------
// Deterministic helpers (forward.cpp mix64 shape; spec.cpp mix64 shape).
// ---------------------------------------------------------------------------
constexpr uint64_t kC1 = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kC2 = 0xbf58476d1ce4e5b9ULL;
constexpr uint64_t kC3 = 0x94d049bb133111ebULL;

inline uint64_t hmix(uint64_t x) {
    x += kC1;
    x = (x ^ (x >> 30)) * kC2;
    x = (x ^ (x >> 27)) * kC3;
    return x ^ (x >> 31);
}
inline uint64_t hcomb(uint64_t h, uint64_t v) {
    return hmix(h ^ (v + kC1 + (h << 6) + (h >> 2)));
}
inline uint64_t fbits(uint64_t v, uint32_t f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return (v << 32) ^ b;
}

using KvVal = std::array<uint64_t, kLayers>;
inline KvVal poison_kv() {
    KvVal v;
    v.fill(0xdeadbeefcafef00dULL);
    return v;
}
inline bool is_zero_kv(const KvVal &v) {
    for (uint64_t x : v) if (x) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Host page pool / slot side buffers / sequence model.
// ---------------------------------------------------------------------------
struct PageData {
    std::array<KvVal, kWindow> rows{};
};

struct PagePool {
    std::vector<PageData> data;
    std::vector<uint8_t> live;
    std::vector<uint32_t> free_list;

    uint32_t alloc() {
        uint32_t id;
        if (!free_list.empty()) {
            id = free_list.back();
            free_list.pop_back();
        } else {
            id = uint32_t(data.size());
            data.push_back(PageData{});
            live.push_back(0);
        }
        data[id] = PageData{};
        live[id] = 1;
        return id;
    }
    void release(uint32_t id) {
        if (id >= live.size() || !live[id]) return;
        live[id] = 0;
        data[id] = PageData{};
        free_list.push_back(id);
    }
    uint32_t live_count() const {
        uint32_t n = 0;
        for (uint8_t x : live) n += x != 0;
        return n;
    }
    uint32_t allocated_count() const { return uint32_t(data.size()); }
};

struct HostSlot {
    PagePool pool;
    std::array<KvVal, kWindow> ring{};
    std::array<float, size_t(3) * 4 * kKVDim> comp_state{};
    std::array<uint16_t, kHidden> dfly_prev_x_norm{};
    std::array<int32_t, 3 * kIndexTopK> dfly_prev_topk{};
};

struct SeqModel {
    SeqState seq;
    HostSlot slot;
};

struct HostConfig {
    bool sampled = false;
    uint32_t force_eos_emit = UINT32_MAX; /* emitted-index at which target returns eos */
};

struct Candidate {
    uint32_t tok = 0;
    uint64_t score = 0;
};

// ---------------------------------------------------------------------------
// Target model: candidate logits from row context; production route_topk_ref.
// ---------------------------------------------------------------------------
const std::array<std::array<float, kExperts>, kLayers> &bias_table() {
    static const auto table = [] {
        std::array<std::array<float, kExperts>, kLayers> t{};
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                uint64_t h = hmix(0xB1A5C0DEULL ^ (uint64_t(l) * kC1) ^ (uint64_t(e + 1) * kC2));
                t[l][e] = (float((h >> 40) & 0xffffu) / 65535.0f) * 0.25f;
            }
        }
        return t;
    }();
    return table;
}

std::array<Candidate, 8> make_candidates(uint64_t ctx, uint32_t &count) {
    std::array<Candidate, 8> out{};
    count = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        uint64_t h = hmix(ctx ^ (uint64_t(i + 1) * kC1));
        uint32_t tok = uint32_t(h % uint64_t(kVocab));
        uint64_t score = hmix(ctx ^ h ^ (uint64_t(i + 11) * kC2));
        bool merged = false;
        for (uint32_t j = 0; j < count; ++j) {
            if (out[j].tok == tok) {
                if (score > out[j].score) out[j].score = score;
                merged = true;
                break;
            }
        }
        if (!merged) out[count++] = {tok, score};
    }
    for (uint32_t i = 1; i < count; ++i) {
        Candidate key = out[i];
        int j = int(i) - 1;
        while (j >= 0 && (out[size_t(j)].score < key.score ||
                          (out[size_t(j)].score == key.score &&
                           out[size_t(j)].tok > key.tok))) {
            out[size_t(j + 1)] = out[size_t(j)];
            --j;
        }
        out[size_t(j + 1)] = key;
    }
    return out;
}

uint32_t target_token_for(const HostConfig &cfg, const SampleParams &sp, uint32_t seq_id,
                          uint64_t row_ctx, uint32_t emitted_index) {
    if (cfg.force_eos_emit != UINT32_MAX && emitted_index == cfg.force_eos_emit &&
        sp.eos_token_id != 0)
        return sp.eos_token_id;
    uint32_t n = 0;
    auto cands = make_candidates(row_ctx, n);
    if (!cfg.sampled) return cands[0].tok;
    double weights[8]{};
    double total = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        weights[i] = double((cands[i].score >> 11) & 0x1fffffULL) + 1.0;
        total += weights[i];
    }
    Rng rng = filtered_rng(sp.seed, 0, seq_id, emitted_index);
    double u = rng.uniform01() * total;
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += weights[i];
        if (u < acc || i + 1 == n) return cands[i].tok;
    }
    return cands[n - 1].tok;
}

// ---------------------------------------------------------------------------
// Row evaluation work item.
// ---------------------------------------------------------------------------
struct RowWork {
    KvVal kv{};
    std::array<std::array<float, kKVDim>, 3> comp_kv{};
    std::array<std::array<float, kKVDim>, 3> comp_gate{};
    std::array<uint64_t, 3> pair_digest{};
    uint64_t ctx_base = 0;
    uint64_t row_ctx = 0;
    uint64_t x_digest = 0;
    std::array<int32_t, 3 * kIndexTopK> dfly_topk_save{};
    std::array<uint32_t, size_t(kLayers) * kTopK> route_ids{};
    std::array<float, size_t(kLayers) * kTopK> route_routes{};
    uint32_t target_token = 0;
    uint32_t abs_pos = 0;
    uint32_t token = 0;
    uint32_t depth = 0;
};

inline float pool_host(float a, float b, float ga, float gb) {
    /* hip/formats.hpp:293-296 hm::pool */
    float m = std::max(ga, gb);
    float wa = std::exp(ga - m);
    float wb = std::exp(gb - m);
    return a * (wa / (wa + wb)) + b * (wb / (wa + wb));
}

// Production compressor shape: state[c] has 4*kKVDim floats:
//   [0,2*kKVDim)   raw kv of last two positions (slot = pos&1)
//   [2*kKVDim,4*kKVDim) raw gate of last two positions.
// Matches runtime_ops.hip:812-846 (ratio-2 pair pooling + state update).
std::array<uint64_t, 3> comp_apply_single(
    std::array<float, size_t(3) * 4 * kKVDim> &state,
    const std::array<std::array<float, kKVDim>, 3> &kv,
    const std::array<std::array<float, kKVDim>, 3> &gate, uint32_t pos) {
    std::array<uint64_t, 3> out{};
    for (uint32_t c = 0; c < 3; ++c) {
        float *s = state.data() + size_t(c) * 4 * kKVDim;
        float *skv = s;
        float *sgate = s + 2 * kKVDim;
        uint64_t pd = 0;
        if (pos & 1u) {
            const uint32_t prev_slot = ((pos - 1u) & 1u) * kKVDim;
            for (uint32_t d = 0; d < kKVDim; ++d) {
                float v = pool_host(skv[prev_slot + d], kv[c][d],
                                    sgate[prev_slot + d], gate[c][d]);
                uint32_t bits;
                std::memcpy(&bits, &v, 4);
                pd = hcomb(pd, bits);
            }
        }
        const uint32_t slot = (pos & 1u) * kKVDim;
        for (uint32_t d = 0; d < kKVDim; ++d) {
            skv[slot + d] = kv[c][d];
            sgate[slot + d] = gate[c][d];
        }
        out[c] = pd;
    }
    return out;
}

void fill_comp_inputs(uint64_t ctx_base, uint32_t pos, uint32_t token, RowWork &w) {
    for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t d = 0; d < kKVDim; ++d) {
            uint64_t hk = hmix(ctx_base ^ ((uint64_t(c) + 1) * 0x100000001b3ULL) ^
                               (uint64_t(d) * 0x9e3779b97f4a7c15ULL) ^
                               (uint64_t(pos) << 32) ^ token);
            uint64_t hg = hmix(ctx_base ^ ((uint64_t(c) + 5) * 0x100000001b3ULL) ^
                               (uint64_t(d) * 0xbf58476d1ce4e5b9ULL) ^
                               (uint64_t(pos) << 33) ^ (uint64_t(token) << 7));
            int32_t ii = int32_t(hk >> 40);
            int32_t gi = int32_t(hg >> 40);
            w.comp_kv[c][d] = float(ii) * (1.0f / 8388608.0f);
            w.comp_gate[c][d] = float(gi) * (1.0f / 8388608.0f);
        }
    }
}

void fill_xnorm(uint64_t x_digest, std::array<uint16_t, kHidden> &out) {
    for (uint32_t i = 0; i < kHidden; ++i) {
        uint64_t h = hmix(x_digest ^ (uint64_t(i + 1) * kC1));
        out[i] = uint16_t(h >> 48);
    }
}

void fill_topk_save(uint64_t row_ctx, std::array<int32_t, 3 * kIndexTopK> &out) {
    for (uint32_t stage = 0; stage < 3; ++stage) {
        for (uint32_t i = 0; i < kIndexTopK; ++i) {
            uint64_t h = hmix(row_ctx ^ ((uint64_t(stage) + 1) * kC2) ^
                              (uint64_t(i + 1) * kC3));
            out[stage * kIndexTopK + i] = int32_t(h % 32768u);
        }
    }
}

RowWork eval_row(const SampleParams &sp, uint32_t seq_id, const HostConfig &cfg,
                 const int64_t *eng_hist,
                 const std::vector<uint32_t> &engram_map,
                 uint64_t prefix_digest,
                 const std::vector<const RowWork *> &ancestors,
                 std::array<float, size_t(3) * 4 * kKVDim> &comp_state,
                 uint32_t abs_pos, uint32_t depth, uint32_t token, uint32_t emitted_index,
                 bool full_work = true) {
    RowWork w;
    w.abs_pos = abs_pos;
    w.depth = depth;
    w.token = token;

    uint64_t h = prefix_digest;
    for (const RowWork *aw : ancestors) {
        for (uint32_t l = 0; l < kLayers; ++l) h = hcomb(h, aw->kv[l]);
    }
    h = hcomb(h, seq_id);
    h = hcomb(h, abs_pos);
    h = hcomb(h, token);
    (void)depth;
    for (size_t i = 0; i + 1 < comp_state.size(); i += 2) {
        uint64_t a = uint64_t(std::bit_cast<uint32_t>(comp_state[i]));
        uint64_t b = uint64_t(std::bit_cast<uint32_t>(comp_state[i + 1]));
        h = hcomb(h, a | (b << 32));
    }
    for (int i = 0; i < 3; ++i) h = hcomb(h, uint64_t(eng_hist[i]));
    h = hcomb(h, uint64_t(engram_comp_id(token, true, engram_map.data())));
    w.ctx_base = h;

    fill_comp_inputs(w.ctx_base, abs_pos, token, w);
    w.pair_digest = comp_apply_single(comp_state, w.comp_kv, w.comp_gate, abs_pos);

    uint64_t rc = hcomb(w.ctx_base, w.pair_digest[0]);
    rc = hcomb(rc, w.pair_digest[1]);
    rc = hcomb(rc, w.pair_digest[2]);
    rc = hcomb(rc, token);
    rc = hcomb(rc, abs_pos);
    w.row_ctx = rc;

    for (uint32_t l = 0; l < kLayers; ++l) {
        uint64_t v = hmix(w.row_ctx ^ (uint64_t(l + 1) * kC1) ^
                          (uint64_t(token) * kC2) ^ (uint64_t(abs_pos) << 24));
        int ci = l == 2 ? 0 : l == 8 ? 1 : l == 14 ? 2 : -1;
        if (ci >= 0 && (abs_pos & 1u))
            v = hmix(v ^ w.pair_digest[size_t(ci)] ^ 0xC0FFEEULL);
        w.kv[l] = v;
    }
    w.target_token = target_token_for(cfg, sp, seq_id, w.row_ctx, emitted_index);
    w.x_digest = hmix(w.row_ctx ^ 0x584E585200000000ULL);

    if (full_work) {
        fill_topk_save(w.row_ctx, w.dfly_topk_save);
        const auto &bias = bias_table();
        std::array<float, kExperts> logits{};
        for (uint32_t l = 0; l < kLayers; ++l) {
            uint64_t lh = hmix(w.row_ctx ^ (uint64_t(l + 1) * kC1) ^
                               (uint64_t(token) * kC2));
            for (uint32_t e = 0; e < kExperts; ++e) {
                uint64_t eh = hmix(lh ^ (uint64_t(e + 1) * kC3));
                logits[e] = (float((eh >> 40) & 0xffffu) / 65535.0f) * 0.4f - 0.2f;
            }
            route_topk_ref(logits.data(), bias[l].data(), kExperts, kTopK,
                           w.route_ids.data() + size_t(l) * kTopK,
                           w.route_routes.data() + size_t(l) * kTopK);
        }
    }
    return w;
}

// ---------------------------------------------------------------------------
// Persisted state helpers.
// ---------------------------------------------------------------------------
KvVal read_kv_at(const SeqModel &m, uint32_t pos, uint32_t total) {
    if (pos >= total) return poison_kv();
    if (pos + uint32_t(kWindow) >= total) return m.slot.ring[pos % kWindow];
    uint32_t logical = pos / kWindow;
    if (logical >= m.seq.pages.size()) return poison_kv();
    uint32_t pg = m.seq.pages[logical];
    if (pg == UINT32_MAX || pg >= m.slot.pool.data.size() || !m.slot.pool.live[pg])
        return poison_kv();
    return m.slot.pool.data[pg].rows[pos % kWindow];
}

uint64_t make_prefix_digest(const SeqModel &m, uint32_t p0) {
    /* Sequential KV fold: extending this accumulator with later rows' KV in
     * position order equals make_prefix_digest at a larger total. */
    uint64_t h = 0x13198a2e03707344ULL;
    for (uint32_t pos = 0; pos < p0; ++pos) {
        KvVal kv = read_kv_at(m, pos, p0);
        for (uint32_t l = 0; l < kLayers; ++l) h = hcomb(h, kv[l]);
    }
    return h;
}

void ensure_page_host(SeqModel &m, uint32_t logical) {
    if (logical >= m.seq.pages.size()) return;
    if (m.seq.pages[logical] == UINT32_MAX) m.seq.pages[logical] = m.slot.pool.alloc();
}

void ensure_pages_host(SeqModel &m, uint32_t p0, uint32_t cnt) {
    if (!cnt) return;
    for (uint32_t L = p0 / kWindow; L <= (p0 + cnt - 1) / kWindow; ++L)
        ensure_page_host(m, L);
}

void host_emit_tokens(SeqState &s, const uint32_t *tokens, uint32_t count, bool index = true) {
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t tok = tokens[i];
        const bool eos = s.sp.eos_token_id && tok == s.sp.eos_token_id;
        ++s.emitted;
        s.history.append(tok, index);
        if (eos) s.finished = true;
    }
}

void clear_after_verify(SeqState &s) {
    s.pending_draft_count = 0;
    s.pending_q_probs.clear();
    s.pending_q_deterministic = false;
    s.pending_q_sharded = false;
    s.pending_q_sharded_count = 0;
    s.pending_q_sparse.clear();
}

void install_predecessor(SeqModel &m, const RowWork &w) {
    fill_xnorm(w.x_digest, m.slot.dfly_prev_x_norm);
    m.slot.dfly_prev_topk = w.dfly_topk_save;
    m.seq.dfly_prev_pos = w.abs_pos;
    m.seq.dfly_prev_valid = true;
}

void init_engram_map(std::vector<uint32_t> &map) {
    map.resize(kVocab);
    for (uint32_t t = 0; t < uint32_t(kVocab); ++t)
        map[t] = uint32_t(hmix(uint64_t(t + 1) * kC1) % HM_ENGRAM_COMPRESSED_VOCAB);
}

uint32_t prompt_token(uint32_t i) {
    /* Repetitive 8-token cycle so suffix n-gram history has structure. */
    return uint32_t(3u + (i % 8u) * 97u);
}

SeqModel make_base(uint32_t seq_id, uint32_t prompt_len, const SampleParams &sp,
                   const HostConfig &cfg, const std::vector<uint32_t> &engram_map) {
    SeqModel m;
    m.seq.seq_id = seq_id;
    m.seq.slot = 0;
    m.seq.active = true;
    m.seq.sp = sp;
    m.seq.has_sample = true;
    m.seq.ema_accept = 3.0f;
    m.seq.eng_hist[0] = m.seq.eng_hist[1] = m.seq.eng_hist[2] = -1;
    m.seq.pages.assign(hmrt::kPageTableStride, UINT32_MAX);
    m.seq.processed = 0;
    m.seq.emitted = 0;

    for (uint32_t i = 0; i < prompt_len; ++i) {
        uint32_t tok = prompt_token(i);
        uint64_t prefix = make_prefix_digest(m, i);
        std::vector<const RowWork *> none;
        RowWork w = eval_row(m.seq.sp, seq_id, cfg, m.seq.eng_hist, engram_map, prefix, none,
                             m.slot.comp_state, i, 0, tok, 0, false);
        eng_hist_step(m.seq.eng_hist, engram_comp_id(tok, true, engram_map.data()));
        ensure_page_host(m, i / kWindow);
        uint32_t pg = m.seq.pages[i / kWindow];
        m.slot.pool.data[pg].rows[i % kWindow] = w.kv;
        m.slot.ring[i % kWindow] = w.kv;
        m.seq.processed = i + 1;
    }
    for (uint32_t i = 0; i < prompt_len; ++i) m.seq.history.append(prompt_token(i), true);
    m.seq.history.append(prompt_token(prompt_len), true); /* parked anchor token */
    return m;
}

// ---------------------------------------------------------------------------
// State comparison / artifact checks.
// ---------------------------------------------------------------------------
std::string view_u64(const KvVal &v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%016llx/%016llx",
                  (unsigned long long)v[0], (unsigned long long)v[kLayers - 1]);
    return buf;
}

std::string compare_models(const SeqModel &a, const SeqModel &b, bool check_policy,
                          bool check_pages = true) {
    const SeqState &sa = a.seq, &sb = b.seq;
    auto chk = [&](bool cond, const char *what) -> std::string {
        return cond ? std::string() : std::string(what);
    };
    std::string why;
    if (!(why = chk(sa.seq_id == sb.seq_id && sa.processed == sb.processed &&
                    sa.emitted == sb.emitted && sa.finished == sb.finished,
                    "basic counters")).empty()) return why;
    if (!(why = chk(sa.sp.temperature == sb.sp.temperature && sa.sp.top_p == sb.sp.top_p &&
                    sa.sp.top_k == sb.sp.top_k && sa.sp.seed == sb.sp.seed &&
                    sa.sp.max_tokens == sb.sp.max_tokens &&
                    sa.sp.eos_token_id == sb.sp.eos_token_id &&
                    sa.sp.flags == sb.sp.flags, "sp")).empty()) return why;
    if (!(why = chk(sa.eng_hist[0] == sb.eng_hist[0] &&
                    sa.eng_hist[1] == sb.eng_hist[1] &&
                    sa.eng_hist[2] == sb.eng_hist[2], "eng_hist")).empty()) return why;
    if (sa.history.end != sb.history.end || sa.history.begin != sb.history.begin ||
        sa.history.tokens != sb.history.tokens ||
        sa.history.previous != sb.history.previous ||
        sa.history.latest != sb.history.latest)
        return "TokenHistory";
    if (sa.pending_draft_count != sb.pending_draft_count ||
        sa.pending_q_deterministic != sb.pending_q_deterministic ||
        sa.pending_q_sharded != sb.pending_q_sharded ||
        sa.pending_q_sharded_count != sb.pending_q_sharded_count ||
        sa.pending_q_probs != sb.pending_q_probs)
        return "pending_drafts/q";
    if (sa.dfly_prev_pos != sb.dfly_prev_pos || sa.dfly_prev_valid != sb.dfly_prev_valid)
        return "drafter pos/valid";
    if (a.slot.dfly_prev_x_norm != b.slot.dfly_prev_x_norm)
        return "drafter x_norm (sibling/predecessor artifact)";
    if (a.slot.dfly_prev_topk != b.slot.dfly_prev_topk)
        return "drafter topk (predecessor/router artifact)";
    if (std::memcmp(a.slot.comp_state.data(), b.slot.comp_state.data(),
                    sizeof(a.slot.comp_state)) != 0)
        return "comp_state";
    if (a.slot.ring != b.slot.ring) return "window ring";
    if (check_policy) {
        if (std::memcmp(&sa.ema_accept, &sb.ema_accept, sizeof(float)) != 0 ||
            sa.reject_streak != sb.reject_streak || sa.backoff_steps != sb.backoff_steps)
            return "adaptive observe policy";
    }
    if (sa.processed != sb.processed) return "processed";
    for (uint32_t pos = 0; pos < sa.processed; ++pos) {
        KvVal va = read_kv_at(a, pos, sa.processed);
        KvVal vb = read_kv_at(b, pos, sb.processed);
        if (va != vb) return "KV at pos " + std::to_string(pos) + " (" +
                                 view_u64(va) + " vs " + view_u64(vb) + ")";
    }
    if (!check_pages) return {};
    const uint32_t used = (sa.processed + kWindow - 1) / kWindow;
    if (a.slot.pool.live_count() != used || b.slot.pool.live_count() != used)
        return "page live/leak accounting liveA=" + std::to_string(a.slot.pool.live_count()) +
               " liveB=" + std::to_string(b.slot.pool.live_count()) +
               " used=" + std::to_string(used);
    for (uint32_t L = 0; L < used; ++L) {
        uint32_t pa = sa.pages[L], pb = sb.pages[L];
        if (pa == UINT32_MAX || pb == UINT32_MAX) return "missing page";
        if (pa >= a.slot.pool.data.size() || !a.slot.pool.live[pa] ||
            pb >= b.slot.pool.data.size() || !b.slot.pool.live[pb])
            return "dead page reference";
    }
    for (uint32_t L = used; L < uint32_t(kPageTableStride); ++L)
        if (sa.pages[L] != UINT32_MAX || sb.pages[L] != UINT32_MAX)
            return "page table entry beyond processed";
    return {};
}

std::string verify_artifacts(const SeqModel &m) {
    const uint32_t used = (m.seq.processed + kWindow - 1) / kWindow;
    if (m.slot.pool.live_count() != used)
        return "leaked live pages live=" + std::to_string(m.slot.pool.live_count()) +
               " used=" + std::to_string(used);
    std::vector<uint8_t> seen(m.slot.pool.data.size(), 0);
    for (uint32_t L = 0; L < uint32_t(kPageTableStride); ++L) {
        uint32_t pg = m.seq.pages[L];
        if (L < used) {
            if (pg == UINT32_MAX || pg >= m.slot.pool.data.size() || !m.slot.pool.live[pg])
                return "missing page for logical " + std::to_string(L);
            if (seen[pg]) return "duplicate page reference";
            seen[pg] = 1;
        } else if (pg != UINT32_MAX) {
            return "nonzero page table beyond processed";
        }
    }
    for (uint32_t L = 0; L < used; ++L) {
        uint32_t pg = m.seq.pages[L];
        for (uint32_t r = 0; r < kWindow; ++r) {
            uint32_t abs = L * kWindow + r;
            if (abs >= m.seq.processed && !is_zero_kv(m.slot.pool.data[pg].rows[r]))
                return "nonzero KV beyond processed at " + std::to_string(abs);
        }
    }
    /* Ring consistency: every slot must hold the expected committed KV row. */
    if (m.seq.processed >= kWindow) {
        for (uint32_t s = 0; s < kWindow; ++s) {
            uint32_t base = m.seq.processed - kWindow;
            uint32_t off = (s + kWindow - (m.seq.processed % kWindow)) % kWindow;
            uint32_t pos = base + off;
            KvVal want = read_kv_at(m, pos, m.seq.processed);
            if (m.slot.ring[s] != want) return "ring stale at slot " + std::to_string(s);
        }
    } else {
        for (uint32_t s = 0; s < kWindow; ++s) {
            if (s < m.seq.processed) {
                KvVal want = read_kv_at(m, s, m.seq.processed);
                if (m.slot.ring[s] != want)
                    return "ring inconsistent at slot " + std::to_string(s);
            } else if (!is_zero_kv(m.slot.ring[s])) {
                return "ring stale beyond processed at slot " + std::to_string(s);
            }
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Unique expert load accounting via production route_topk_ref + MoeBucket.
// ---------------------------------------------------------------------------
struct ExpertCost {
    uint32_t unique_loads = 0;  /* sum over layers of distinct (layer, expert) */
    uint32_t job_rows = 0;      /* executed rows * kLayers * kTopK */
    std::array<uint32_t, kLayers> per_layer_unique{};
};

ExpertCost unique_experts(const std::vector<RowWork> &works,
                          const std::vector<uint32_t> &rows) {
    ExpertCost out;
    if (rows.empty()) return out;
    std::vector<uint32_t> ids(rows.size() * kTopK);
    std::vector<float> routes(rows.size() * kTopK);
    out.job_rows = uint32_t(rows.size()) * kLayers * kTopK;
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (size_t i = 0; i < rows.size(); ++i) {
            const RowWork &w = works[rows[i]];
            for (uint32_t k = 0; k < kTopK; ++k) {
                ids[i * kTopK + k] = w.route_ids[size_t(l) * kTopK + k];
                routes[i * kTopK + k] = w.route_routes[size_t(l) * kTopK + k];
            }
        }
        MoeBucket b = moe_bucket_experts(ids.data(), routes.data(), uint32_t(rows.size()),
                                         kTopK, kExperts);
        uint32_t uni = 0;
        for (uint32_t e = 0; e < uint32_t(kExperts); ++e)
            if (b.offsets[e + 1] > b.offsets[e]) ++uni;
        out.per_layer_unique[l] = uni;
        out.unique_loads += uni;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Linear reference path (unmodified v8 eager contiguous semantics).
// ---------------------------------------------------------------------------
struct LinearResult {
    std::vector<uint32_t> emitted;
    uint32_t rows = 0;
    uint32_t valid_rows = 0;
    bool ok = false;
};

LinearResult linear_verify(SeqModel &m, const std::vector<uint32_t> &drafts,
                           const HostConfig &cfg, const std::vector<uint32_t> &engram_map,
                           std::vector<RowWork> *works_out = nullptr) {
    LinearResult res;
    const uint32_t V = uint32_t(drafts.size()) + 1u;
    if (V > kSpecMaxRows || V > kSpecBatchRows || m.seq.processed >= uint32_t(HM_CONTEXT_MAX))
        return res;
    if (m.seq.sp.max_tokens && m.seq.emitted >= m.seq.sp.max_tokens) return res;
    const uint32_t p0 = m.seq.processed;
    const uint32_t emitted_before = m.seq.emitted;
    if (uint64_t(p0) + V > uint64_t(HM_CONTEXT_MAX)) return res;
    if (m.seq.history.end <= p0) return res;
    const uint32_t anchor = m.seq.history.at(p0);
    std::vector<uint32_t> row_tokens(V);
    row_tokens[0] = anchor;
    for (uint32_t r = 1; r < V; ++r) row_tokens[r] = drafts[r - 1];
    for (uint32_t r = 0; r < V; ++r)
        if (row_tokens[r] >= uint32_t(kVocab)) return res;

    SpecPages snap(m.seq.pages, p0, V);
    const std::array<int64_t, 3> hist_snap = {m.seq.eng_hist[0], m.seq.eng_hist[1],
                                              m.seq.eng_hist[2]};
    const auto comp_snap = m.slot.comp_state;
    const auto ring_before = m.slot.ring;
    const uint64_t prefix_digest = make_prefix_digest(m, p0);

    ensure_pages_host(m, p0, V);

    std::vector<RowWork> works(V);
    std::array<KvVal, kSpecMaxRows> journal{};
    auto comp_cur = comp_snap;
    std::array<int64_t, 3> eng_cur = hist_snap;
    std::vector<const RowWork *> anc;
    anc.reserve(V);
    for (uint32_t r = 0; r < V; ++r) {
        const uint32_t pos = p0 + r;
        works[r] = eval_row(m.seq.sp, m.seq.seq_id, cfg, eng_cur.data(), engram_map, prefix_digest,
                            anc, comp_cur, pos, r, row_tokens[r], emitted_before + r, true);
        eng_hist_step(eng_cur.data(), engram_comp_id(row_tokens[r], true, engram_map.data()));
        anc.push_back(&works[r]);
        if (r < uint32_t(kWindow)) {
            if (pos < uint32_t(kWindow)) journal[r] = KvVal{};
            else journal[r] = ring_before[pos % kWindow];
        } else {
            journal[r] = works[r - kWindow].kv;
        }
        uint32_t L = pos / kWindow;
        uint32_t pg = m.seq.pages[L];
        m.slot.pool.data[pg].rows[pos % kWindow] = works[r].kv;
    }
    const uint32_t tail = std::min<uint32_t>(V, kWindow);
    const uint32_t skip = V - tail;
    for (uint32_t r = skip; r < V; ++r) m.slot.ring[(p0 + r) % kWindow] = works[r].kv;
    m.slot.comp_state = comp_cur;
    std::copy_n(eng_cur.begin(), 3, m.seq.eng_hist);

    uint32_t remaining = UINT32_MAX;
    if (m.seq.sp.max_tokens != 0) remaining = m.seq.sp.max_tokens - m.seq.emitted;
    std::vector<uint32_t> emitted_tokens;
    if (cfg.sampled) {
        std::vector<uint32_t> dvec(drafts.begin(), drafts.end());
        auto st = verify_one_hot({dvec.data(), dvec.size()}, remaining, m.seq.sp.eos_token_id,
                                 emitted_tokens, [&](unsigned i, uint32_t *token) {
                                     *token = works[i].target_token;
                                     return HM_ENGINE_OK;
                                 });
        if (st != HM_ENGINE_OK) return res;
    } else {
        uint32_t draft_arr[kSpecMaxRows]{};
        uint32_t picks[kSpecMaxRows]{};
        for (uint32_t r = 0; r < V; ++r) picks[r] = works[r].target_token;
        for (uint32_t r = 0; r + 1 < V; ++r) draft_arr[r] = drafts[r];
        uint32_t accepted = greedy_commit_count(picks, draft_arr, V, remaining,
                                                m.seq.sp.eos_token_id);
        emitted_tokens.assign(picks, picks + accepted);
    }
    const uint32_t valid_rows = spec_valid_rows(V, uint32_t(emitted_tokens.size()));
    if (valid_rows == 0 || valid_rows > V) return res;

    if (valid_rows < V) {
        const uint32_t rejected = V - valid_rows;
        const uint32_t restore = journal_restore_count(rejected);
        for (uint32_t j = 0; j < restore; ++j) {
            uint32_t row = valid_rows + j;
            m.slot.ring[(p0 + row) % kWindow] = journal[row];
        }
        for (uint32_t p = (snap.start + valid_rows - 1u) / kWindow + 1u; p <= snap.last; ++p) {
            uint32_t idx = p - snap.start / kWindow;
            if (snap.original[idx] != UINT32_MAX || m.seq.pages[p] == UINT32_MAX) continue;
            m.slot.pool.release(m.seq.pages[p]);
            m.seq.pages[p] = UINT32_MAX;
        }
        m.slot.comp_state = comp_snap;
        for (uint32_t r = 0; r < valid_rows; ++r) {
            (void)comp_apply_single(m.slot.comp_state, works[r].comp_kv, works[r].comp_gate,
                                    p0 + r);
        }
        std::vector<uint32_t> rb_tok(valid_rows);
        std::vector<uint8_t> rb_valid(valid_rows, 1);
        for (uint32_t r = 0; r < valid_rows; ++r) rb_tok[r] = works[r].token;
        int64_t hsnap[3] = {hist_snap[0], hist_snap[1], hist_snap[2]};
        eng_hist_rollback(m.seq.eng_hist, hsnap, rb_tok.data(), rb_valid.data(), valid_rows,
                          engram_map.data());
    }

    install_predecessor(m, works[valid_rows - 1]);
    m.seq.observe(V, valid_rows);
    m.seq.processed += valid_rows;
    host_emit_tokens(m.seq, emitted_tokens.data(), uint32_t(emitted_tokens.size()));
    clear_after_verify(m.seq);

    res.emitted = emitted_tokens;
    res.rows = V;
    res.valid_rows = valid_rows;
    res.ok = true;
    if (works_out) *works_out = std::move(works);
    return res;
}

// ---------------------------------------------------------------------------
// Single-fork plan preparation + isolated commit.
// ---------------------------------------------------------------------------
struct Overlay {
    std::vector<uint32_t> logical;
    std::vector<uint32_t> page;
    uint32_t find(uint32_t L) const {
        for (size_t i = 0; i < logical.size(); ++i)
            if (logical[i] == L) return page[i];
        return UINT32_MAX;
    }
};

struct ForkPrepared {
    SingleForkPlan plan;
    std::vector<RowWork> works;
    ForkWalkResult walk;
    ForkCommitMap map;
    std::array<Overlay, 2> overlay{};
    std::array<std::array<int64_t, 3>, 2> branch_final_eng{};
    bool valid = false;
    bool overlays_built = false;
};

ForkPlanError prepare_fork(const SeqModel &m, const SingleForkInput &in, const HostConfig &cfg,
                           const std::vector<uint32_t> &engram_map, ForkPrepared &prep) {
    prep = ForkPrepared{};
    SingleForkPlan plan;
    ForkPlanError err = build_single_fork_plan(in, plan);
    if (err != ForkPlanError::Ok) return err;
    err = validate_single_fork_plan(plan, &m.seq);
    if (err != ForkPlanError::Ok) return err;
    if (m.seq.sp.max_tokens && m.seq.emitted >= m.seq.sp.max_tokens)
        return ForkPlanError::BadPosition;
    prep.plan = plan;
    prep.works.resize(plan.rows);
    const uint32_t p0 = plan.p0;
    const uint64_t prefix_digest = make_prefix_digest(m, p0);
    auto comp_trunk = m.slot.comp_state;
    std::array<int64_t, 3> eng_trunk = {m.seq.eng_hist[0], m.seq.eng_hist[1], m.seq.eng_hist[2]};
    std::vector<const RowWork *> trunk_anc;
    trunk_anc.reserve(plan.rows);
    for (uint32_t r = 0; r <= plan.fork_row; ++r) {
        const auto &fr = plan.layout[r];
        prep.works[r] = eval_row(plan.sp, plan.seq_id, cfg, eng_trunk.data(), engram_map,
                                 prefix_digest, trunk_anc, comp_trunk, fr.row.abs_pos,
                                 fr.depth, fr.row.token_id,
                                 plan.emitted_before + fr.depth, true);
        eng_hist_step(eng_trunk.data(), engram_comp_id(fr.row.token_id, true, engram_map.data()));
        trunk_anc.push_back(&prep.works[r]);
    }
    const auto comp_after_trunk = comp_trunk;
    const auto eng_after_trunk = eng_trunk;
    for (uint32_t b = 0; b < 2; ++b) {
        auto comp_b = comp_after_trunk;
        auto eng_b = eng_after_trunk;
        std::vector<const RowWork *> anc = trunk_anc;
        const auto &br = plan.branch[b];
        for (uint32_t j = 0; j < br.len; ++j) {
            const uint32_t r = br.base_row + j;
            const auto &fr = plan.layout[r];
            prep.works[r] = eval_row(plan.sp, plan.seq_id, cfg, eng_b.data(), engram_map,
                                     prefix_digest, anc, comp_b, fr.row.abs_pos, fr.depth,
                                     fr.row.token_id, plan.emitted_before + fr.depth, true);
            eng_hist_step(eng_b.data(), engram_comp_id(fr.row.token_id, true, engram_map.data()));
            anc.push_back(&prep.works[r]);
        }
        prep.branch_final_eng[b] = eng_b;
    }

    ForkWalkInput win{};
    for (uint32_t r = 0; r < plan.rows; ++r)
        win.target_token[r] = prep.works[r].target_token;
    uint32_t remaining = UINT32_MAX;
    if (plan.sp.max_tokens != 0) remaining = plan.sp.max_tokens - plan.emitted_before;
    win.remaining = remaining;
    win.eos_token_id = plan.sp.eos_token_id;
    prep.walk = walk_single_fork(plan, win);
    prep.map = build_fork_commit_map(plan, prep.walk);
    if (!verify_commit_map(plan, prep.map)) return ForkPlanError::BadState;

    /* Build explicit per-branch COW KV overlays from the accepted-row pool.
     * Both overlays are allocated from the base pool and stay live as scratch
     * until commit, so a missed release is observable in live page accounting. */
    SeqModel &pool_owner = const_cast<SeqModel &>(m);
    for (uint32_t b = 0; b < 2; ++b) {
        const auto &br = plan.branch[b];
        Overlay ov;
        const uint32_t max_depth = br.leaf_depth;
        const uint32_t L0 = p0 / kWindow;
        const uint32_t L1 = (p0 + max_depth) / kWindow;
        for (uint32_t L = L0; L <= L1; ++L) {
            uint32_t np = pool_owner.slot.pool.alloc();
            uint32_t old = m.seq.pages[L];
            if (old != UINT32_MAX && old < pool_owner.slot.pool.data.size() &&
                pool_owner.slot.pool.live[old])
                pool_owner.slot.pool.data[np] = pool_owner.slot.pool.data[old];
            ov.logical.push_back(L);
            ov.page.push_back(np);
        }
        /* Materialise trunk + own branch rows only (never sibling rows). */
        for (uint32_t d = 0; d <= max_depth; ++d) {
            uint32_t r = plan.row_at_depth(d, b);
            if (r == kForkNone) return ForkPlanError::BadShape;
            const uint32_t abs = p0 + d;
            uint32_t pg = ov.find(abs / kWindow);
            if (pg == UINT32_MAX) return ForkPlanError::BadShape;
            pool_owner.slot.pool.data[pg].rows[abs % kWindow] = prep.works[r].kv;
        }
        prep.overlay[b] = std::move(ov);
    }
    prep.overlays_built = true;
    prep.valid = true;
    return ForkPlanError::Ok;
}

void release_overlays(SeqModel &m, ForkPrepared &prep, const std::vector<uint32_t> *adopted) {
    if (!prep.overlays_built) return;
    for (uint32_t b = 0; b < 2; ++b) {
        for (uint32_t pg : prep.overlay[b].page) {
            if (adopted) {
                bool keep = false;
                for (uint32_t a : *adopted) if (a == pg) { keep = true; break; }
                if (keep) continue;
            }
            m.slot.pool.release(pg);
        }
        prep.overlay[b].logical.clear();
        prep.overlay[b].page.clear();
    }
    prep.overlays_built = false;
}

void zero_page_tail(PageData &pd, uint32_t logical, uint32_t keep_until_pos) {
    for (uint32_t r = 0; r < kWindow; ++r) {
        uint32_t abs = logical * kWindow + r;
        if (abs >= keep_until_pos) pd.rows[r] = KvVal{};
    }
}

enum class ForkFault : uint8_t {
    None = 0,
    LeakRejectedOverlay,
    LastRowPredecessor,
    ContiguousReplay,
    DoubleEmit,
};

bool apply_fork_commit(SeqModel &m, ForkPrepared &prep, const std::vector<uint32_t> &engram_map,
                       std::string *err = nullptr, ForkFault fault = ForkFault::None) {
    auto fail = [&](const char *w) {
        if (err) *err = w;
        return false;
    };
    if (!prep.valid || !prep.overlays_built) return fail("not prepared");
    const SingleForkPlan &plan = prep.plan;
    const ForkCommitMap &map = prep.map;
    if (!verify_commit_map(plan, map) || map.valid_rows == 0) return fail("bad map");
    const uint32_t p0 = plan.p0;
    const uint32_t valid = map.valid_rows;
    const uint32_t new_processed = p0 + valid;
    const uint32_t Lmax = (new_processed - 1u) / kWindow;

    std::vector<uint32_t> adopted;
    if (map.accepted_branch < 2) {
        const uint32_t b = map.accepted_branch;
        const Overlay &ov = prep.overlay[b];
        for (uint32_t L = p0 / kWindow; L <= Lmax; ++L) {
            uint32_t np = ov.find(L);
            if (np == UINT32_MAX) return fail("accepted overlay missing page");
            uint32_t old = m.seq.pages[L];
            zero_page_tail(m.slot.pool.data[np], L, new_processed);
            m.seq.pages[L] = np;
            adopted.push_back(np);
            if (old != UINT32_MAX && old != np) m.slot.pool.release(old);
        }
    } else {
        /* No branch selected: only trunk rows are kept; materialise them
         * directly into sequence pages without adopting either branch overlay. */
        for (uint32_t L = p0 / kWindow; L <= Lmax; ++L) {
            uint32_t pg = m.seq.pages[L];
            if (pg == UINT32_MAX) {
                pg = m.slot.pool.alloc();
                m.seq.pages[L] = pg;
            }
            for (uint32_t r = 0; r < kWindow; ++r) {
                uint32_t abs = L * kWindow + r;
                if (abs >= p0 && abs < new_processed) {
                    uint32_t depth = abs - p0;
                    uint32_t row = plan.row_at_depth(depth, map.accepted_branch);
                    if (row == kForkNone) return fail("missing keep row");
                    m.slot.pool.data[pg].rows[r] = prep.works[row].kv;
                } else if (abs >= new_processed) {
                    m.slot.pool.data[pg].rows[r] = KvVal{};
                }
            }
        }
    }
    if (fault == ForkFault::LeakRejectedOverlay) {
        std::vector<uint32_t> keep_all = adopted;
        for (uint32_t b = 0; b < 2; ++b)
            for (uint32_t pg : prep.overlay[b].page) keep_all.push_back(pg);
        release_overlays(m, prep, &keep_all);
    } else {
        release_overlays(m, prep, &adopted);
    }

    if (fault == ForkFault::ContiguousReplay) {
        /* Contiguous prefix assumptions: layout rows [0,valid) used as path. */
        for (uint32_t r = 0; r < valid && r < plan.rows; ++r)
            m.slot.ring[(p0 + r) % kWindow] = prep.works[r].kv;
    } else {
        for (uint32_t d = 0; d < valid; ++d) {
            const uint32_t r = map.keep_rows[d];
            m.slot.ring[prep.works[r].abs_pos % kWindow] = prep.works[r].kv;
        }
    }
    auto comp = m.slot.comp_state;
    if (fault == ForkFault::ContiguousReplay) {
        for (uint32_t r = 0; r < valid && r < plan.rows; ++r)
            (void)comp_apply_single(comp, prep.works[r].comp_kv, prep.works[r].comp_gate, p0 + r);
    } else {
        for (uint32_t d = 0; d < map.comp_replay_count; ++d) {
            const uint32_t r = map.comp_replay_rows[d];
            (void)comp_apply_single(comp, prep.works[r].comp_kv, prep.works[r].comp_gate,
                                    prep.works[r].abs_pos);
        }
    }
    m.slot.comp_state = comp;
    int64_t hsnap[3] = {m.seq.eng_hist[0], m.seq.eng_hist[1], m.seq.eng_hist[2]};
    if (fault == ForkFault::ContiguousReplay) {
        std::vector<uint32_t> ngt(valid);
        std::vector<uint8_t> ngv(valid, 1);
        for (uint32_t r = 0; r < valid && r < plan.rows; ++r) ngt[r] = prep.works[r].token;
        eng_hist_rollback(m.seq.eng_hist, hsnap, ngt.data(), ngv.data(), valid, engram_map.data());
    } else {
        std::vector<uint32_t> ngt(map.ngram_tokens.begin(),
                                  map.ngram_tokens.begin() + map.ngram_rows);
        std::vector<uint8_t> ngv(map.ngram_valid.begin(),
                                 map.ngram_valid.begin() + map.ngram_rows);
        eng_hist_rollback(m.seq.eng_hist, hsnap, ngt.data(), ngv.data(), map.ngram_rows,
                          engram_map.data());
    }

    if (fault == ForkFault::LastRowPredecessor)
        install_predecessor(m, prep.works[plan.rows - 1]);
    else
        install_predecessor(m, prep.works[map.predecessor_row]);
    m.seq.observe(plan.rows, valid);
    m.seq.processed = new_processed;
    host_emit_tokens(m.seq, map.emitted_tokens.data(), map.emitted_count);
    if (fault == ForkFault::DoubleEmit)
        host_emit_tokens(m.seq, map.emitted_tokens.data(), map.emitted_count);
    clear_after_verify(m.seq);
    prep.valid = false;
    return true;
}

// ---------------------------------------------------------------------------
// Serial oracle: one plain decode step (no speculation).
// ---------------------------------------------------------------------------
bool serial_step(SeqModel &m, const HostConfig &cfg, const std::vector<uint32_t> &engram_map) {
    const uint32_t p0 = m.seq.processed;
    if (m.seq.sp.max_tokens && m.seq.emitted >= m.seq.sp.max_tokens) return false;
    if (p0 >= uint32_t(HM_CONTEXT_MAX) || m.seq.history.end <= p0) return false;
    const uint32_t anchor = m.seq.history.at(p0);
    const uint64_t prefix_digest = make_prefix_digest(m, p0);
    std::vector<const RowWork *> none;
    RowWork w = eval_row(m.seq.sp, m.seq.seq_id, cfg, m.seq.eng_hist, engram_map,
                         prefix_digest, none, m.slot.comp_state, p0, 0, anchor,
                         m.seq.emitted, true);
    eng_hist_step(m.seq.eng_hist, engram_comp_id(anchor, true, engram_map.data()));
    ensure_page_host(m, p0 / kWindow);
    uint32_t pg = m.seq.pages[p0 / kWindow];
    m.slot.pool.data[pg].rows[p0 % kWindow] = w.kv;
    m.slot.ring[p0 % kWindow] = w.kv;
    uint32_t tok = w.target_token;
    install_predecessor(m, w);
    m.seq.observe(1, 1);
    m.seq.processed += 1;
    host_emit_tokens(m.seq, &tok, 1);
    clear_after_verify(m.seq);
    return true;
}

// ---------------------------------------------------------------------------
// Drafter fixture: simulates the target model on its own context shadows to
// freeze a proposal before verification (no target-pass outputs consulted).
// ---------------------------------------------------------------------------
struct DraftScenario {
    uint64_t step_id = 1;
    uint32_t shared_len = 0;
    uint32_t lenA = 1, lenB = 1;
    int correct_branch = 0; /* 0 A, 1 B, -1 none matches at fork */
    bool identical = false;
    int inject_depth = -1;  /* 1-based token depth relative to p0 */
    int inject_branch = -1; /* -1 trunk, 0 A, 1 B */
    uint64_t inject_seed = 0;
    uint64_t distractor_seed = 1;
};

uint32_t wrong_token(uint32_t pred, uint64_t seed, uint32_t depth) {
    uint32_t t = uint32_t(hmix(seed ^ (uint64_t(depth) * kC1) ^ 0xBADF00DULL) % uint64_t(kVocab));
    if (t == pred) t = (t + 1u) % uint32_t(kVocab);
    return t;
}

uint32_t distractor_token(uint32_t pred, uint64_t seed, uint32_t depth, uint32_t branch) {
    uint32_t t = wrong_token(pred, seed ^ (uint64_t(branch + 1) * kC2), depth);
    if (t == pred) t = (t + 2u) % uint32_t(kVocab);
    return t;
}

struct PathShadow {
    SampleParams sp;
    uint32_t seq_id = 0;
    uint32_t p0 = 0;
    uint32_t emitted_before = 0;
    uint64_t prefix_digest = 0;
    std::array<float, size_t(3) * 4 * kKVDim> comp{};
    std::array<int64_t, 3> eng{-1, -1, -1};
    std::vector<RowWork> works;
};

PathShadow init_shadow(const SeqModel &base) {
    PathShadow sh;
    sh.sp = base.seq.sp;
    sh.seq_id = base.seq.seq_id;
    sh.p0 = base.seq.processed;
    sh.emitted_before = base.seq.emitted;
    sh.prefix_digest = make_prefix_digest(base, base.seq.processed);
    sh.comp = base.slot.comp_state;
    sh.eng = {base.seq.eng_hist[0], base.seq.eng_hist[1], base.seq.eng_hist[2]};
    sh.works.reserve(32);
    return sh;
}

uint32_t eval_shadow_row(PathShadow &sh, const HostConfig &cfg,
                         const std::vector<uint32_t> &engram_map, uint32_t depth,
                         uint32_t token) {
    std::vector<const RowWork *> anc;
    anc.reserve(sh.works.size());
    for (const RowWork &w : sh.works) anc.push_back(&w);
    RowWork w = eval_row(sh.sp, sh.seq_id, cfg, sh.eng.data(), engram_map, sh.prefix_digest, anc,
                         sh.comp, sh.p0 + depth, depth, token, sh.emitted_before + depth,
                         false);
    eng_hist_step(sh.eng.data(), engram_comp_id(token, true, engram_map.data()));
    uint32_t pred = w.target_token;
    sh.works.push_back(std::move(w));
    return pred;
}

SingleForkInput build_proposal(const SeqModel &base, const DraftScenario &sc,
                               const HostConfig &cfg, const std::vector<uint32_t> &engram_map) {
    SingleForkInput in{};
    const uint32_t p0 = base.seq.processed;
    const uint32_t anchor = base.seq.history.at(p0);
    in.step_id = sc.step_id;
    in.seq_id = base.seq.seq_id;
    in.slot_index = base.seq.slot >= 0 ? uint32_t(base.seq.slot) : 0u;
    in.p0 = p0;
    in.emitted = base.seq.emitted;
    in.anchor_token = anchor;
    in.max_tokens = base.seq.sp.max_tokens;
    in.sp = base.seq.sp;
    in.shared_len = sc.shared_len;

    PathShadow sh = init_shadow(base);
    uint32_t tok = anchor;
    uint32_t fork_pred = 0;
    for (uint32_t d = 0; d <= sc.shared_len; ++d) {
        uint32_t pred = eval_shadow_row(sh, cfg, engram_map, d, tok);
        if (d < sc.shared_len) {
            uint32_t prop = pred;
            uint32_t depth = d + 1u;
            if (sc.inject_branch == -1 && sc.inject_depth == int(depth))
                prop = wrong_token(pred, sc.inject_seed, depth);
            in.shared_tokens[d] = prop;
            tok = prop;
        } else {
            fork_pred = pred;
        }
    }

    auto build_branch = [&](uint32_t b, uint32_t len, const PathShadow &start,
                            bool force_first_wrong) -> std::vector<uint32_t> {
        std::vector<uint32_t> tokv(len);
        PathShadow bs = start;
        bs.works.reserve(start.works.size() + len + 2);
        uint32_t first_depth = sc.shared_len + 1u;
        uint32_t first;
        if (force_first_wrong) {
            first = distractor_token(fork_pred, sc.distractor_seed, first_depth, b);
        } else if (b == uint32_t(std::max(sc.correct_branch, 0))) {
            first = fork_pred;
        } else {
            first = distractor_token(fork_pred, sc.distractor_seed, first_depth, b);
        }
        if (sc.inject_branch == int(b) && sc.inject_depth == int(first_depth))
            first = wrong_token(fork_pred, sc.inject_seed, first_depth);
        tokv[0] = first;
        for (uint32_t j = 1; j < len; ++j) {
            uint32_t depth_row = sc.shared_len + j;
            uint32_t pred = eval_shadow_row(bs, cfg, engram_map, depth_row, tokv[j - 1]);
            uint32_t prop = pred;
            uint32_t tok_depth = sc.shared_len + j + 1u;
            if (sc.inject_branch == int(b) && sc.inject_depth == int(tok_depth))
                prop = wrong_token(pred, sc.inject_seed, tok_depth);
            tokv[j] = prop;
        }
        return tokv;
    };

    if (sc.identical) {
        if (sc.lenA != sc.lenB) return in;
        auto a = build_branch(0, sc.lenA, sh, false);
        for (uint32_t j = 0; j < sc.lenA; ++j) {
            in.branch_tokens[0][j] = a[j];
            in.branch_tokens[1][j] = a[j];
        }
        in.branch_len[0] = sc.lenA;
        in.branch_len[1] = sc.lenB;
    } else {
        bool first_wrong = sc.correct_branch == -1;
        auto a = build_branch(0, sc.lenA, sh, first_wrong);
        auto b = build_branch(1, sc.lenB, sh, first_wrong);
        for (uint32_t j = 0; j < sc.lenA; ++j) in.branch_tokens[0][j] = a[j];
        for (uint32_t j = 0; j < sc.lenB; ++j) in.branch_tokens[1][j] = b[j];
        in.branch_len[0] = sc.lenA;
        in.branch_len[1] = sc.lenB;
    }
    return in;
}


// ---------------------------------------------------------------------------
// Test plumbing.
// ---------------------------------------------------------------------------
int g_fails = 0;
void expect(bool cond, const std::string &name, const std::string &detail = "") {
    std::printf("  [%s] %s%s%s\n", cond ? "PASS" : "FAIL", name.c_str(),
                detail.empty() ? "" : " — ", detail.c_str());
    if (!cond) ++g_fails;
}

// ---------------------------------------------------------------------------
// Test helpers.
// ---------------------------------------------------------------------------
SingleForkInput direct_input(uint32_t p0, uint32_t seq_id, const SampleParams &sp,
                             uint32_t anchor, uint32_t shared_len,
                             const std::vector<uint32_t> &shared,
                             const std::vector<uint32_t> &a,
                             const std::vector<uint32_t> &b, uint64_t step_id = 1) {
    SingleForkInput in{};
    in.step_id = step_id;
    in.seq_id = seq_id;
    in.slot_index = 0;
    in.p0 = p0;
    in.emitted = 0;
    in.anchor_token = anchor;
    in.max_tokens = sp.max_tokens;
    in.sp = sp;
    in.shared_len = shared_len;
    for (uint32_t i = 0; i < shared_len; ++i) in.shared_tokens[i] = shared[i];
    in.branch_len[0] = uint32_t(a.size());
    in.branch_len[1] = uint32_t(b.size());
    for (size_t i = 0; i < a.size(); ++i) in.branch_tokens[0][i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) in.branch_tokens[1][i] = b[i];
    return in;
}

ForkWalkInput full_accept_walk(const SingleForkPlan &p, uint32_t branch, uint32_t bonus,
                               uint32_t eos = 0) {
    ForkWalkInput w{};
    w.target_token.fill(777);
    w.eos_token_id = eos;
    w.remaining = UINT32_MAX;
    for (uint32_t d = 1; d <= p.shared_len; ++d) w.target_token[d - 1] = p.shared_tokens[d - 1];
    const auto &br = p.branch[branch];
    w.target_token[p.fork_row] = br.tokens[0];
    for (uint32_t j = 0; j + 1 < br.len; ++j)
        w.target_token[br.base_row + j] = br.tokens[j + 1];
    w.target_token[br.leaf_row] = bonus;
    return w;
}

bool policy_matches(const SeqState &got, const SeqState &base, uint32_t rows, uint32_t valid) {
    SeqState exp = base;
    exp.observe(rows, valid);
    return std::memcmp(&got.ema_accept, &exp.ema_accept, sizeof(float)) == 0 &&
           got.reject_streak == exp.reject_streak && got.backoff_steps == exp.backoff_steps;
}

void test_plan_and_walk_controls() {
    std::printf("== plan layout, shape stability and walk/map controls ==\n");
    SampleParams sp{};
    sp.temperature = 0.f;
    sp.eos_token_id = 0;
    sp.flags = 1;
    auto in = direct_input(126, 7, sp, 5, 2, {10, 11}, {20, 21, 22}, {30, 31});
    SingleForkPlan p;
    ForkPlanError e = build_single_fork_plan(in, p);
    expect(e == ForkPlanError::Ok, "build valid single-fork plan",
           fork_plan_error_name(e));
    expect(p.rows == 8 && p.fork_row == 2 && p.branch[0].base_row == 3 &&
           p.branch[0].leaf_row == 5 && p.branch[0].leaf_depth == 5 &&
           p.branch[0].leaf_pos == 131 && p.branch[1].base_row == 6 &&
           p.branch[1].leaf_row == 7 && p.branch[1].leaf_depth == 4 &&
           p.branch[1].leaf_pos == 130,
           "shape-stable leaf positions and row blocks");
    bool pos_ok = true, anc_ok = true, sib_ok = true;
    for (uint32_t r = 0; r < p.rows; ++r) {
        const auto &fr = p.layout[r];
        if (fr.row.abs_pos != p.p0 + fr.depth) pos_ok = false;
        for (uint32_t a = 0; a < p.rows; ++a) {
            if (!fr.ancestors.contains(uint16_t(a))) continue;
            if (a >= r) anc_ok = false; /* ancestor must precede row */
            if (fr.branch == kForkBranchA && p.layout[a].branch == kForkBranchB) sib_ok = false;
            if (fr.branch == kForkBranchB && p.layout[a].branch == kForkBranchA) sib_ok = false;
        }
        /* Expected ancestor sets exact. */
        for (uint32_t a = 0; a < r; ++a) {
            bool should = true;
            if (fr.branch == kForkBranchB && p.layout[a].branch == kForkBranchA) should = false;
            if (fr.ancestors.contains(uint16_t(a)) != should) anc_ok = false;
        }
    }
    expect(pos_ok && anc_ok && sib_ok,
           "rows position-correct; ancestor ranges include path and exclude sibling");
    expect(p.layout[6].ancestors.count == 1 && p.layout[7].ancestors.count == 2 &&
           p.layout[7].ancestors.begin[0] == 0 && p.layout[7].ancestors.end[0] == 3 &&
           p.layout[7].ancestors.begin[1] == 6 && p.layout[7].ancestors.end[1] == 7,
           "branch B row 1 attends trunk only; row 2 attends trunk + earlier B");

    /* Same shape, different token contents. */
    auto in2 = direct_input(126, 7, sp, 6, 2, {12, 13}, {24, 25, 26}, {34, 35});
    SingleForkPlan p2;
    expect(build_single_fork_plan(in2, p2) == ForkPlanError::Ok && same_shape(p, p2),
           "leaf/layout geometry independent of token values");
    expect(!same_shape(p, [&] {
               SingleForkPlan q = p;
               q.branch[1].len = 1;
               q.branch[1].leaf_row = q.branch[1].base_row;
               q.branch[1].leaf_depth = 3;
               q.branch[1].leaf_pos = q.p0 + 3;
               q.rows = 7;
               return q;
           }()),
           "shape compares lengths/leaves, not only p0");

    /* Validation failures. */
    {
        SingleForkPlan bad = p;
        bad.layout[1].row.token_id = uint32_t(kVocab);
        expect(validate_single_fork_plan(bad, nullptr) == ForkPlanError::BadToken,
               "reject token >= kVocab");
        bad = p;
        bad.layout[7].ancestors.begin[1] = 3;
        bad.layout[7].ancestors.end[1] = 7;
        expect(validate_single_fork_plan(bad, nullptr) == ForkPlanError::BadAncestors,
               "reject sibling row in ancestor ranges");
        bad = p;
        bad.branch[0].leaf_row++;
        expect(validate_single_fork_plan(bad, nullptr) == ForkPlanError::BadLeaf,
               "reject shifted leaf row");
        bad = p;
        bad.p0 = uint32_t(HM_CONTEXT_MAX) - 1u;
        for (uint32_t r = 0; r < bad.rows; ++r)
            bad.layout[r].row.abs_pos = bad.p0 + bad.layout[r].depth;
        for (uint32_t b = 0; b < kForkBranches; ++b)
            bad.branch[b].leaf_pos = bad.p0 + bad.branch[b].leaf_depth;
        expect(validate_single_fork_plan(bad, nullptr) == ForkPlanError::ContextLimit,
               "reject HM_CONTEXT_MAX overflow");
        auto too = direct_input(126, 7, sp, 5, 200, std::vector<uint32_t>(200, 10),
                                std::vector<uint32_t>(200, 20), std::vector<uint32_t>(200, 30));
        SingleForkPlan tp;
        expect(build_single_fork_plan(too, tp) == ForkPlanError::TooManyRows,
               "reject rows > kSpecMaxRows");
        auto zero = direct_input(126, 7, sp, 5, 0, {}, {}, {30});
        expect(build_single_fork_plan(zero, tp) == ForkPlanError::BadShape,
               "reject empty branch");
    }

    /* Walk: full A acceptance. */
    auto check_full = [&](uint32_t branch, uint32_t bonus) {
        ForkWalkInput w = full_accept_walk(p, branch, bonus);
        ForkWalkResult wr = walk_single_fork(p, w);
        ForkCommitMap m = build_fork_commit_map(p, wr);
        bool ok = verify_commit_map(p, m);
        const auto &br = p.branch[branch];
        const uint32_t exp_em = p.shared_len + br.len + 1u;
        expect(ok && wr.reason == ForkStopReason::Bonus &&
               wr.accepted_branch == branch && wr.emitted_count == exp_em &&
               wr.valid_rows == exp_em && m.predecessor_row == br.leaf_row &&
               m.predecessor_pos == p.p0 + p.shared_len + br.len &&
               m.branch_keep_rows[branch] == br.len &&
               m.branch_keep_rows[1 - branch] == 0 &&
               m.branch_reject_rows[1 - branch] == p.branch[1 - branch].len &&
               m.ring_restore_count == 0,
               branch == 0 ? "full branch A acceptance commit map"
                           : "full branch B acceptance commit map (non-contiguous plan rows)",
               "reason=" + std::to_string(int(wr.reason)) + " em=" +
                   std::to_string(wr.emitted_count) + " pred=" +
                   std::to_string(m.predecessor_row));
        return std::pair{wr, m};
    };
    auto [wa, ma] = check_full(0, 40);
    (void)wa; (void)ma;
    auto [wb, mb] = check_full(1, 41);
    expect(mb.keep_rows[0] == 0 && mb.keep_rows[1] == 1 && mb.keep_rows[2] == 2 &&
           mb.keep_rows[3] == 6 && mb.keep_rows[4] == 7,
           "branch B kept rows follow depth path [0,1,2,6,7], not layout prefix");

    /* Trunk mismatch at depth 1 and depth 2. */
    {
        ForkWalkInput w = full_accept_walk(p, 0, 40);
        w.target_token[0] = 99;
        ForkWalkResult wr = walk_single_fork(p, w);
        ForkCommitMap m = build_fork_commit_map(p, wr);
        expect(wr.reason == ForkStopReason::Mismatch && wr.emitted_count == 1 &&
               wr.valid_rows == 1 && wr.accepted_branch == kForkNone &&
               verify_commit_map(p, m) && m.predecessor_row == 0 &&
               m.ring_restore_count == 2 && m.ring_restore_rows[0] == 1 &&
               m.ring_restore_rows[1] == 2,
               "trunk mismatch depth 1: rollback rows and ring restore map");
    }
    {
        ForkWalkInput w = full_accept_walk(p, 0, 40);
        w.target_token[1] = 98;
        ForkWalkResult wr = walk_single_fork(p, w);
        ForkCommitMap m = build_fork_commit_map(p, wr);
        expect(wr.reason == ForkStopReason::Mismatch && wr.emitted_count == 2 &&
               wr.valid_rows == 2 && m.predecessor_row == 1 &&
               m.ring_restore_count == 1 && m.ring_restore_rows[0] == 2 &&
               m.ngram_rows == 2 && m.ngram_tokens[0] == 5 &&
               m.ngram_tokens[1] == 10,
               "trunk mismatch depth 2: eng_hist/comp map uses accepted path tokens");
    }
    /* Fork rejection (neither branch first token matches). */
    {
        ForkWalkInput w = full_accept_walk(p, 0, 40);
        w.target_token[p.fork_row] = 97;
        ForkWalkResult wr = walk_single_fork(p, w);
        ForkCommitMap m = build_fork_commit_map(p, wr);
        expect(wr.reason == ForkStopReason::Mismatch && wr.emitted_count == 3 &&
               wr.accepted_branch == kForkNone && wr.accepted_drafts == 2 &&
               m.predecessor_row == p.fork_row && m.branch_keep_rows[0] == 0 &&
               m.branch_keep_rows[1] == 0 && m.ring_restore_count == 0 &&
               verify_commit_map(p, m),
               "fork rejection keeps trunk rows only, both branches rejected");
    }
    /* Mid-branch A mismatch at branch token j=1. */
    {
        ForkWalkInput w = full_accept_walk(p, 0, 40);
        w.target_token[p.branch[0].base_row] = 96;
        ForkWalkResult wr = walk_single_fork(p, w);
        ForkCommitMap m = build_fork_commit_map(p, wr);
        expect(wr.reason == ForkStopReason::Mismatch && wr.accepted_branch == 0 &&
               wr.emitted_count == 4 && wr.valid_rows == 4 &&
               m.predecessor_row == p.branch[0].base_row &&
               m.branch_keep_rows[0] == 1 && m.keep[3] && !m.keep[4] && !m.keep[5] &&
               verify_commit_map(p, m),
               "mid-branch A rejection keeps only verified A prefix row");
    }
    /* Identical-token branches. */
    {
        auto id_in = direct_input(126, 7, sp, 5, 1, {10}, {20, 21}, {20, 21});
        SingleForkPlan ip;
        expect(build_single_fork_plan(id_in, ip) == ForkPlanError::Ok,
               "identical-token branches build valid plan");
        ForkWalkInput w = full_accept_walk(ip, 0, 40);
        ForkWalkResult wr = walk_single_fork(ip, w);
        ForkCommitMap m = build_fork_commit_map(ip, wr);
        const uint32_t exp_em = 1 + 2 + 1;
        expect(wr.reason == ForkStopReason::Bonus && wr.accepted_branch == 0 &&
               wr.emitted_count == exp_em && wr.accepted_drafts == 3 &&
               m.branch_keep_rows[0] == 2 && m.branch_keep_rows[1] == 0 &&
               m.branch_reject_rows[1] == 2 && verify_commit_map(ip, m),
               "identical-token branches commit once canonically (no double count)");
        w.target_token[ip.branch[0].base_row] = 95;
        ForkWalkResult wr2 = walk_single_fork(ip, w);
        expect(wr2.reason == ForkStopReason::Mismatch && wr2.accepted_branch == 0 &&
               wr2.emitted_count == 3,
               "identical-token branch mismatch stays on canonical A path");
    }
    /* EOS control. */
    {
        auto e_in = direct_input(126, 7, sp, 5, 0, {}, {20}, {30});
        SingleForkPlan ep;
        expect(build_single_fork_plan(e_in, ep) == ForkPlanError::Ok, "EOS plan builds");
        ForkWalkInput w = full_accept_walk(ep, 0, 40, 20);
        ForkWalkResult wr = walk_single_fork(ep, w);
        ForkCommitMap m = build_fork_commit_map(ep, wr);
        expect(wr.reason == ForkStopReason::Eos && wr.eos && wr.emitted_count == 1 &&
               wr.valid_rows == 1 && m.eos && verify_commit_map(ep, m) &&
               m.predecessor_row == 0,
               "EOS at fork token stops and commits one row");
        LinearEquivalent le = linear_equivalent(ep, wr);
        expect(le.rows == 1 && le.drafts == 0 && !le.rejects,
               "EOS linear equivalence is single bonus row");
    }
    /* MaxTokens controls. */
    {
        ForkWalkInput w = full_accept_walk(p, 0, 40);
        w.remaining = 2;
        ForkWalkResult wr = walk_single_fork(p, w);
        ForkCommitMap m = build_fork_commit_map(p, wr);
        expect(wr.reason == ForkStopReason::MaxTokens && wr.emitted_count == 2 &&
               m.predecessor_row == 1 && verify_commit_map(p, m),
               "max_tokens cuts inside shared trunk");
        w = full_accept_walk(p, 0, 40);
        w.remaining = 3;
        wr = walk_single_fork(p, w);
        m = build_fork_commit_map(p, wr);
        expect(wr.reason == ForkStopReason::MaxTokens && wr.emitted_count == 3 &&
               wr.accepted_branch == 0 && m.predecessor_row == 2 &&
               verify_commit_map(p, m),
               "max_tokens cuts at fork token; branch row not kept");
        LinearEquivalent le = linear_equivalent(p, wr);
        expect(le.rows == 3 && le.drafts == 2 && !le.rejects &&
               le.expected_valid_rows == 3,
               "max_tokens linear equivalence matches chain width");
    }
    /* Linear equivalence shape for mismatch. */
    {
        ForkWalkInput w = full_accept_walk(p, 0, 40);
        w.target_token[0] = 99;
        ForkWalkResult wr = walk_single_fork(p, w);
        LinearEquivalent le = linear_equivalent(p, wr);
        expect(le.rejects && le.rows == 2 && le.drafts == 1 &&
               le.expected_valid_rows == 1 && le.draft_tokens[0] != 99,
               "mismatch linear equivalence adds one rejected draft row");
    }
}

struct ScCase {
    const char *name;
    DraftScenario sc;
    int expect_branch; /* -1 kForkNone */
    ForkStopReason expect_reason;
};

std::vector<ScCase> scenario_cases() {
    std::vector<ScCase> v;
    auto add = [&](const char *name, DraftScenario sc, int branch, ForkStopReason r) {
        sc.step_id = 1;
        v.push_back({name, sc, branch, r});
    };
    { DraftScenario d; d.shared_len = 0; d.lenA = 2; d.lenB = 2; d.correct_branch = 0;
      add("s0 A2 B2 -> A", d, 0, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 0; d.lenA = 2; d.lenB = 2; d.correct_branch = 1;
      add("s0 A2 B2 -> B", d, 1, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 0; d.lenA = 1; d.lenB = 1; d.correct_branch = 1;
      add("s0 A1 B1 -> B", d, 1, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 3; d.lenB = 2; d.correct_branch = 0;
      add("s2 A3 B2 -> A", d, 0, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 3; d.lenB = 2; d.correct_branch = 1;
      add("s2 A3 B2 -> B", d, 1, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 2; d.lenB = 3; d.correct_branch = 1;
      add("s2 A2 B3 -> B", d, 1, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 1; d.lenA = 2; d.lenB = 1; d.correct_branch = -1;
      add("s1 fork reject", d, -1, ForkStopReason::Mismatch); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 2; d.lenB = 2; d.correct_branch = 0;
      d.inject_depth = 1; d.inject_branch = -1; d.inject_seed = 11;
      add("s2 trunk mismatch d1", d, -1, ForkStopReason::Mismatch); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 2; d.lenB = 2; d.correct_branch = 0;
      d.inject_depth = 2; d.inject_branch = -1; d.inject_seed = 12;
      add("s2 trunk mismatch d2", d, -1, ForkStopReason::Mismatch); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 3; d.lenB = 2; d.correct_branch = 0;
      d.inject_depth = 2 + 2; d.inject_branch = 0; d.inject_seed = 13;
      add("s2 A3 mid-branch mismatch", d, 0, ForkStopReason::Mismatch); }
    { DraftScenario d; d.shared_len = 2; d.lenA = 2; d.lenB = 3; d.correct_branch = 1;
      d.inject_depth = 2 + 2; d.inject_branch = 1; d.inject_seed = 14;
      add("s2 B3 mid-branch mismatch", d, 1, ForkStopReason::Mismatch); }
    { DraftScenario d; d.shared_len = 0; d.lenA = 2; d.lenB = 2; d.correct_branch = 0;
      d.identical = true;
      add("s0 identical branches", d, 0, ForkStopReason::Bonus); }
    { DraftScenario d; d.shared_len = 1; d.lenA = 2; d.lenB = 2; d.correct_branch = 0;
      d.identical = true; d.inject_depth = 2; d.inject_branch = 0; d.inject_seed = 15;
      add("s1 identical reject at fork token", d, -1, ForkStopReason::Mismatch); }
    { DraftScenario d; d.shared_len = 1; d.lenA = 2; d.lenB = 2; d.correct_branch = 0;
      d.identical = true; d.inject_depth = 3; d.inject_branch = 0; d.inject_seed = 16;
      add("s1 identical mid-branch mismatch", d, 0, ForkStopReason::Mismatch); }
    return v;
}

void run_single_step(const std::vector<uint32_t> &engram_map, SeqModel base,
                     const ScCase &sc, bool sampled, const HostConfig &cfg_in) {
    SeqModel f = base;
    HostConfig cfg = cfg_in;
    cfg.sampled = sampled;
    ForkPrepared prep;
    ForkPlanError err = prepare_fork(f, build_proposal(base, sc.sc, cfg, engram_map), cfg,
                                     engram_map, prep);
    expect(err == ForkPlanError::Ok, std::string(sc.name) + " prepare", fork_plan_error_name(err));
    if (err != ForkPlanError::Ok) return;
    std::string vis = compare_models(base, f, false, false);
    expect(vis.empty(), std::string(sc.name) + " verification leaves committed state untouched",
           vis);
    const int got_branch = prep.walk.accepted_branch == kForkNone
                               ? -1 : int(prep.walk.accepted_branch);
    expect(got_branch == sc.expect_branch && prep.walk.reason == sc.expect_reason,
           std::string(sc.name) + " walk outcome",
           "branch=" + std::to_string(got_branch) + " reason=" +
               std::to_string(int(prep.walk.reason)) + " emitted=" +
               std::to_string(prep.walk.emitted_count));
    expect(verify_commit_map(prep.plan, prep.map) &&
               ForkIsolationContract::kv_branch_overlays_only &&
               ForkIsolationContract::drafter_saves_row_from_commit_map,
           std::string(sc.name) + " commit map/isolation contract consistent");
    {
        std::array<RowPlan, kSpecMaxRows> rows{};
        expect(materialize_row_plans(prep.plan, {rows.data(), prep.plan.rows}) &&
                   rows[0].token_id == prep.plan.anchor_token &&
                   rows[prep.plan.rows - 1].abs_pos == prep.plan.branch[1].leaf_pos,
               std::string(sc.name) + " materializes production RowPlan rows");
    }
    std::string aerr;
    bool applied = apply_fork_commit(f, prep, engram_map, &aerr);
    expect(applied, std::string(sc.name) + " commit", aerr);
    if (!applied) return;
    std::string art = verify_artifacts(f);
    expect(art.empty(), std::string(sc.name) + " no sibling/leak artifacts", art);
    if (!art.empty()) return;

    /* Differential against unmodified linear path. */
    LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
    expect(le.rows > 0 && le.expected_valid_rows == prep.walk.valid_rows &&
           le.expected_emitted == prep.walk.emitted_count,
           std::string(sc.name) + " linear equivalence descriptor");
    SeqModel l = base;
    std::vector<uint32_t> drafts(le.draft_tokens.begin(), le.draft_tokens.begin() + le.drafts);
    LinearResult lr = linear_verify(l, drafts, cfg, engram_map);
    bool same_emit = lr.ok && lr.rows == le.rows && lr.valid_rows == prep.walk.valid_rows &&
                     lr.emitted.size() == prep.walk.emitted_count;
    for (uint32_t i = 0; same_emit && i < prep.walk.emitted_count; ++i)
        if (lr.emitted[i] != prep.walk.emitted_tokens[i]) same_emit = false;
    expect(same_emit, std::string(sc.name) + " fork vs linear emitted tokens",
           "linear ok=" + std::to_string(lr.ok) + " rows=" + std::to_string(lr.rows) +
               " valid=" + std::to_string(lr.valid_rows));
    if (!same_emit) return;
    const bool policy_cmp = lr.rows > 1 && !(lr.rows == 2 && lr.valid_rows == 2);
    std::string diff = compare_models(f, l, policy_cmp);
    expect(diff.empty(), std::string(sc.name) + " fork vs linear state",
           policy_cmp ? diff : (diff.empty() ? "policy observe width handled separately" : diff));
    if (!diff.empty()) return;
    if (!policy_cmp) {
        bool pok = policy_matches(f.seq, base.seq, prep.plan.rows, prep.walk.valid_rows) &&
                   policy_matches(l.seq, base.seq, lr.rows, lr.valid_rows);
        expect(pok, std::string(sc.name) + " fork/linear observe policy matches production rules");
    }

    /* Differential against serial oracle advanced token by token. */
    SeqModel s = base;
    std::vector<uint32_t> stoks;
    for (uint32_t i = 0; i < prep.walk.emitted_count; ++i) {
        if (!serial_step(s, cfg, engram_map)) break;
        stoks.push_back(s.seq.history.at(s.seq.processed));
    }
    bool serial_tok_ok = stoks.size() == prep.walk.emitted_count;
    for (uint32_t i = 0; serial_tok_ok && i < stoks.size(); ++i)
        if (stoks[i] != prep.walk.emitted_tokens[i]) serial_tok_ok = false;
    expect(serial_tok_ok, std::string(sc.name) + " fork vs serial tokens");
    if (serial_tok_ok) {
        std::string sd = compare_models(f, s, false);
        expect(sd.empty(), std::string(sc.name) + " fork vs serial non-policy state", sd);
        std::string sa = verify_artifacts(s);
        expect(sa.empty(), std::string(sc.name) + " serial artifacts", sa);
    }
}

void test_single_step_differential(const std::vector<uint32_t> &engram_map) {
    std::printf("== single-step differential: fork vs unmodified linear vs serial ==\n");
    auto cases = scenario_cases();
    const uint32_t prompts[] = {126, 127, 128, 130};
    for (bool sampled : {false, true}) {
        SampleParams sp{};
        sp.temperature = sampled ? 0.7f : 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0x5EED1234ULL;
        sp.max_tokens = 0;
        sp.eos_token_id = 0;
        sp.flags = 1;
        HostConfig cfg;
        cfg.sampled = sampled;
        for (uint32_t plen : prompts) {
            SeqModel base = make_base(7, plen, sp, cfg, engram_map);
            for (const auto &c : cases)
                run_single_step(engram_map, base, c, sampled, cfg);
        }
    }
}


void test_negative_controls(const std::vector<uint32_t> &engram_map) {
    std::printf("== negative controls (must detect each injected fault) ==\n");
    SampleParams sp{};
    sp.temperature = 0.f;
    sp.eos_token_id = 0;
    sp.flags = 1;
    HostConfig cfg;

    auto build_good_and_linear = [&](uint32_t prompt_len, const DraftScenario &sc,
                                     SeqModel &base_out, SeqModel &lin_out,
                                     ForkPrepared &prep_out, LinearResult &lr_out) {
        base_out = make_base(31, prompt_len, sp, cfg, engram_map);
        SingleForkInput in = build_proposal(base_out, sc, cfg, engram_map);
        SeqModel good = base_out;
        expect(prepare_fork(good, in, cfg, engram_map, prep_out) == ForkPlanError::Ok,
               std::string("neg setup prepare: ") + (sc.shared_len ? "trunked" : "s0"));
        std::string ae;
        expect(apply_fork_commit(good, prep_out, engram_map, &ae),
               "neg setup commit", ae);
        LinearEquivalent le = linear_equivalent(prep_out.plan, prep_out.walk);
        lin_out = SeqModel(base_out);
        std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                     le.draft_tokens.begin() + le.drafts);
        lr_out = linear_verify(lin_out, drafts, cfg, engram_map);
        expect(lr_out.ok && compare_models(good, lin_out, false).empty(),
               "neg setup good fork == linear");
        base_out = SeqModel(good); /* return committed good model */
    };

    /* 1. Mask-only sibling storage collision: last writer B overwrites A KV. */
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 0;
        SeqModel good, lin; ForkPrepared prep; LinearResult lr;
        build_good_and_linear(126, sc, good, lin, prep, lr);
        SeqModel bad = good;
        const SingleForkPlan &p = prep.plan;
        for (uint32_t r = 0; r < p.rows; ++r) {
            uint32_t abs = prep.works[r].abs_pos;
            if (abs < p.p0 || abs >= good.seq.processed) continue;
            uint32_t pg = bad.seq.pages[abs / kWindow];
            if (pg != UINT32_MAX && pg < bad.slot.pool.data.size())
                bad.slot.pool.data[pg].rows[abs % kWindow] = prep.works[r].kv;
            bad.slot.ring[abs % kWindow] = prep.works[r].kv;
        }
        bool kv_bad = read_kv_at(bad, 127, bad.seq.processed) !=
                      read_kv_at(good, 127, good.seq.processed);
        std::string d = compare_models(bad, lin, false);
        expect(kv_bad && !d.empty(),
               "mask-only shared page/ring siblings corrupt accepted KV",
               "reason=" + d + " pos127 bad=" +
                   view_u64(read_kv_at(bad, 127, bad.seq.processed)) + " want=" +
                   view_u64(read_kv_at(good, 127, good.seq.processed)));
    }

    /* 2. Contiguous prefix rollback mis-commits accepted branch B. */
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 1;
        SampleParams spb = sp;
        SeqModel base = make_base(31, 126, spb, cfg, engram_map);
        SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
        SeqModel bad = base;
        ForkPrepared prep;
        expect(prepare_fork(bad, in, cfg, engram_map, prep) == ForkPlanError::Ok,
               "contiguous rollback: prepare");
        release_overlays(bad, prep, nullptr);
        LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
        SeqModel lin = base;
        std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                     le.draft_tokens.begin() + le.drafts);
        LinearResult lr = linear_verify(lin, drafts, cfg, engram_map);
        const uint32_t p0 = prep.plan.p0;
        const uint32_t V = prep.plan.rows;
        const uint32_t valid = prep.map.valid_rows;
        SpecPages snap(bad.seq.pages, p0, V);
        int64_t hsnap[3] = {bad.seq.eng_hist[0], bad.seq.eng_hist[1], bad.seq.eng_hist[2]};
        auto comp_snap = bad.slot.comp_state;
        auto ring_before = bad.slot.ring;
        ensure_pages_host(bad, p0, V);
        std::array<KvVal, kSpecMaxRows> journal{};
        for (uint32_t r = 0; r < V; ++r) {
            uint32_t pos = p0 + r;
            uint32_t pg = bad.seq.pages[pos / kWindow];
            bad.slot.pool.data[pg].rows[pos % kWindow] = prep.works[r].kv;
            if (r < uint32_t(kWindow)) {
                if (pos < uint32_t(kWindow)) journal[r] = KvVal{};
                else journal[r] = ring_before[pos % kWindow];
            } else journal[r] = prep.works[r - kWindow].kv;
        }
        for (uint32_t r = 0; r < V; ++r) bad.slot.ring[(p0 + r) % kWindow] = prep.works[r].kv;
        auto comp = comp_snap;
        for (uint32_t r = 0; r < V; ++r)
            (void)comp_apply_single(comp, prep.works[r].comp_kv, prep.works[r].comp_gate, p0 + r);
        bad.slot.comp_state = comp;
        std::array<int64_t, 3> eng = {hsnap[0], hsnap[1], hsnap[2]};
        for (uint32_t r = 0; r < V; ++r)
            eng_hist_step(eng.data(), engram_comp_id(prep.works[r].token, true,
                                                     engram_map.data()));
        std::copy_n(eng.begin(), 3, bad.seq.eng_hist);
        if (valid < V) {
            const uint32_t restore = journal_restore_count(V - valid);
            for (uint32_t j = 0; j < restore; ++j) {
                uint32_t row = valid + j;
                bad.slot.ring[(p0 + row) % kWindow] = journal[row];
            }
            for (uint32_t pg = (snap.start + valid - 1u) / kWindow + 1u; pg <= snap.last; ++pg) {
                uint32_t idx = pg - snap.start / kWindow;
                if (snap.original[idx] != UINT32_MAX || bad.seq.pages[pg] == UINT32_MAX)
                    continue;
                bad.slot.pool.release(bad.seq.pages[pg]);
                bad.seq.pages[pg] = UINT32_MAX;
            }
            bad.slot.comp_state = comp_snap;
            for (uint32_t r = 0; r < valid; ++r)
                (void)comp_apply_single(bad.slot.comp_state, prep.works[r].comp_kv,
                                        prep.works[r].comp_gate, p0 + r);
            std::vector<uint32_t> tok(valid);
            std::vector<uint8_t> vv(valid, 1);
            for (uint32_t r = 0; r < valid; ++r) tok[r] = prep.works[r].token;
            eng_hist_rollback(bad.seq.eng_hist, hsnap, tok.data(), vv.data(), valid,
                              engram_map.data());
        }
        install_predecessor(bad, prep.works[valid - 1]);
        bad.seq.observe(V, valid);
        bad.seq.processed += valid;
        host_emit_tokens(bad.seq, prep.map.emitted_tokens.data(), prep.map.emitted_count);
        clear_after_verify(bad.seq);
        std::string d = compare_models(bad, lin, false);
        expect(!d.empty(), "contiguous suffix rollback fails when branch B accepted",
               "reason=" + d);
    }

    /* 3. Compressor pair mixing across siblings at same position parity. */
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 1;
        SeqModel good, lin; ForkPrepared prep; LinearResult lr;
        build_good_and_linear(126, sc, good, lin, prep, lr);
        const SingleForkPlan &p = prep.plan;
        const uint32_t p0 = p.p0;
        /* Fresh base for exact mixed-prefix simulation. */
        SeqModel base = make_base(31, 126, sp, cfg, engram_map);
        auto comp_mix = base.slot.comp_state;
        auto eng_mix = base.seq.eng_hist;
        for (uint32_t r = 0; r <= p.fork_row; ++r)
            (void)comp_apply_single(comp_mix, prep.works[r].comp_kv, prep.works[r].comp_gate,
                                    prep.works[r].abs_pos);
        /* Process sibling branch A rows into the same shared comp/eng state. */
        for (uint32_t r = p.branch[0].base_row; r <= p.branch[0].leaf_row; ++r) {
            (void)comp_apply_single(comp_mix, prep.works[r].comp_kv, prep.works[r].comp_gate,
                                    prep.works[r].abs_pos);
            eng_hist_step(eng_mix, engram_comp_id(prep.works[r].token, true,
                                                  engram_map.data()));
        }
        const uint32_t b_row = p.branch[1].base_row;
        std::vector<const RowWork *> anc;
        for (uint32_t r = 0; r <= p.fork_row; ++r) anc.push_back(&prep.works[r]);
        std::array<int64_t, 3> eng_arr = {eng_mix[0], eng_mix[1], eng_mix[2]};
        uint64_t prefix = make_prefix_digest(base, p0);
        RowWork wrong = eval_row(sp, base.seq.seq_id, cfg, eng_arr.data(), engram_map, prefix,
                                 anc, comp_mix, prep.works[b_row].abs_pos,
                                 prep.works[b_row].depth, prep.works[b_row].token,
                                 base.seq.emitted + prep.works[b_row].depth, true);
        bool comp_diff = wrong.pair_digest != prep.works[b_row].pair_digest ||
                         wrong.kv != prep.works[b_row].kv;
        expect(comp_diff, "compressor sibling pair mixing changes B-row pair/KV digest",
               "pair0 " + std::to_string(wrong.pair_digest[0]) + " vs " +
                   std::to_string(prep.works[b_row].pair_digest[0]));
        SeqModel bad = good;
        uint32_t abs = prep.works[b_row].abs_pos;
        uint32_t pg = bad.seq.pages[abs / kWindow];
        bad.slot.pool.data[pg].rows[abs % kWindow] = wrong.kv;
        bad.slot.ring[abs % kWindow] = wrong.kv;
        std::string d = compare_models(bad, lin, false);
        expect(!d.empty(), "compressor mixed-pair KV artifact detected against linear",
               "reason=" + d);
    }

    /* 4. TokenHistory append-only index rollback impossibility + eager fault. */
    {
        SeqModel base = make_base(33, 126, sp, cfg, engram_map);
        TokenHistory clean = base.seq.history;
        TokenHistory dirty = base.seq.history;
        dirty.append(111, true);
        dirty.append(222, true);
        dirty.end = clean.end; /* naive rewind of public cursor only */
        clean.append(333, true);
        dirty.append(333, true);
        bool hist_diff = clean.tokens != dirty.tokens ||
                         clean.previous != dirty.previous ||
                         clean.latest != dirty.latest;
        expect(hist_diff,
               "minimal failing production example: TokenHistory cannot roll back siblings "
               "(append-only hash chains)",
               "rewinding end leaves previous/latest/tokens divergent");
    }
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 1;
        SeqModel good, lin; ForkPrepared prep; LinearResult lr;
        build_good_and_linear(126, sc, good, lin, prep, lr);
        SeqModel bad = good;
        TokenHistory polluted;
        /* Start from base history: approximate by taking good history prefix before
         * emitted tokens is not directly available; rebuild from a fresh base. */
        SeqModel base = make_base(31, 126, sp, cfg, engram_map);
        polluted = base.seq.history;
        for (uint32_t r = 0; r < prep.plan.rows; ++r)
            polluted.append(prep.works[r].token, true);
        for (uint32_t i = 0; i < prep.map.emitted_count; ++i)
            polluted.append(prep.map.emitted_tokens[i], true);
        bad.seq.history = polluted;
        std::string d = compare_models(bad, lin, false);
        expect(d == "TokenHistory", "eager sibling TokenHistory append detected", "reason=" + d);
        SeqModel bad2 = good;
        int64_t hsnap[3] = {base.seq.eng_hist[0], base.seq.eng_hist[1], base.seq.eng_hist[2]};
        std::vector<uint32_t> tok(prep.map.valid_rows);
        std::vector<uint8_t> vv(prep.map.valid_rows, 1);
        for (uint32_t r = 0; r < prep.map.valid_rows; ++r)
            tok[r] = prep.works[r].token; /* contiguous layout prefix, wrong path */
        std::copy_n(hsnap, 3, bad2.seq.eng_hist);
        eng_hist_rollback(bad2.seq.eng_hist, hsnap, tok.data(), vv.data(),
                          prep.map.valid_rows, engram_map.data());
        std::string d2 = compare_models(bad2, lin, false);
        expect(d2 == "eng_hist", "eng_hist contiguous-prefix rollback detected", "reason=" + d2);
    }

    /* 5. Commit fault hooks: last-row predecessor, contiguous replay, leak, double emit. */
    {
        /* Last row predecessor on A accepted where B leaf is last layout row. */
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 3; sc.correct_branch = 0;
        SeqModel base = make_base(31, 126, sp, cfg, engram_map);
        SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
        SeqModel f = base;
        ForkPrepared prep;
        expect(prepare_fork(f, in, cfg, engram_map, prep) == ForkPlanError::Ok,
               "last-row predecessor fault prepare");
        uint32_t last_row = prep.plan.rows - 1u;
        bool rows_differ = last_row != prep.map.predecessor_row &&
                           prep.works[last_row].dfly_topk_save !=
                               prep.works[prep.map.predecessor_row].dfly_topk_save;
        std::string ae;
        expect(apply_fork_commit(f, prep, engram_map, &ae, ForkFault::LastRowPredecessor),
               "last-row predecessor fault apply", ae);
        LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
        SeqModel lin = base;
        std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                     le.draft_tokens.begin() + le.drafts);
        LinearResult lr = linear_verify(lin, drafts, cfg, engram_map);
        std::string d = compare_models(f, lin, false);
        expect(rows_differ && !d.empty() && d.find("drafter") != std::string::npos,
               "save_predecessor last-row assumption leaks sibling B leaf to drafter",
               "reason=" + d);
        expect(lr.ok, "last-row fault linear reference ok");
    }
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 1;
        SeqModel base = make_base(31, 126, sp, cfg, engram_map);
        SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
        SeqModel f = base;
        ForkPrepared prep;
        expect(prepare_fork(f, in, cfg, engram_map, prep) == ForkPlanError::Ok,
               "contiguous replay fault prepare");
        std::string ae;
        expect(apply_fork_commit(f, prep, engram_map, &ae, ForkFault::ContiguousReplay),
               "contiguous replay fault apply", ae);
        LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
        SeqModel lin = base;
        std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                     le.draft_tokens.begin() + le.drafts);
        LinearResult lr = linear_verify(lin, drafts, cfg, engram_map);
        std::string d = compare_models(f, lin, false);
        expect(lr.ok && !d.empty(), "contiguous replay/ring/eng/comp fault detected",
               "reason=" + d);
    }
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 1;
        SeqModel base = make_base(31, 126, sp, cfg, engram_map);
        SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
        SeqModel f = base;
        ForkPrepared prep;
        expect(prepare_fork(f, in, cfg, engram_map, prep) == ForkPlanError::Ok,
               "leak fault prepare");
        std::string ae;
        expect(apply_fork_commit(f, prep, engram_map, &ae, ForkFault::LeakRejectedOverlay),
               "leak fault apply", ae);
        std::string art = verify_artifacts(f);
        expect(!art.empty() && art.find("leaked") != std::string::npos,
               "forgotten rejected-overlay page release detected", "reason=" + art);
    }
    {
        DraftScenario sc; sc.shared_len = 0; sc.lenA = 1; sc.lenB = 1; sc.correct_branch = 0;
        sc.identical = true;
        SeqModel base = make_base(31, 126, sp, cfg, engram_map);
        SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
        SeqModel f = base;
        ForkPrepared prep;
        expect(prepare_fork(f, in, cfg, engram_map, prep) == ForkPlanError::Ok,
               "double-emit identical fault prepare");
        std::string ae;
        expect(apply_fork_commit(f, prep, engram_map, &ae, ForkFault::DoubleEmit),
               "double-emit fault apply", ae);
        SeqModel good = base;
        ForkPrepared gp;
        expect(prepare_fork(good, in, cfg, engram_map, gp) == ForkPlanError::Ok &&
               apply_fork_commit(good, gp, engram_map),
               "double-emit positive identical control commit");
        std::string d = compare_models(f, good, false);
        expect(!d.empty(), "identical-token double commit/append detected", "reason=" + d);
    }
    SampleParams sp_s = sp;
    sp_s.temperature = 0.7f;
    expect(single_fork_supports_sampling(sp, false) &&
           single_fork_supports_sampling(sp, true) &&
           single_fork_supports_sampling(sp_s, true) &&
           !single_fork_supports_sampling(sp_s, false),
           "mode helper: greedy/one-hot supported, general sampled-q fails closed");
}

void test_stream_differential(const std::vector<uint32_t> &engram_map) {
    std::printf("== multi-step stream differential (page boundaries, stream parity) ==\n");
    for (bool sampled : {false, true}) {
        SampleParams sp{};
        sp.temperature = sampled ? 0.7f : 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0xA11CEULL;
        sp.max_tokens = 0;
        sp.eos_token_id = 0;
        sp.flags = 1;
        HostConfig cfg;
        cfg.sampled = sampled;
        const uint32_t plen = 240;
        SeqModel serial = make_base(41, plen, sp, cfg, engram_map);
        SeqModel fork = serial;
        SeqModel linear_state = serial;
        auto cases = scenario_cases();
        const int steps = sampled ? 18 : 36;
        std::vector<uint32_t> fork_stream, serial_stream;
        uint32_t passes = 0, reached_fork = 0, tokens_total = 0;
        uint32_t branch_a = 0, branch_b = 0;
        bool all_ok = true;
        for (int step = 0; step < steps && all_ok; ++step) {
            const char *cname = cases[size_t(step + (sampled ? 5 : 0)) % cases.size()].name;
            DraftScenario sc = cases[size_t(step + (sampled ? 5 : 0)) % cases.size()].sc;
            sc.step_id = uint64_t(step + 1);
            SeqState policy_base = fork.seq;
            SeqState linear_policy_base = linear_state.seq;
            SingleForkInput in = build_proposal(fork, sc, cfg, engram_map);
            SeqModel f = fork;
            ForkPrepared prep;
            ForkPlanError err = prepare_fork(f, in, cfg, engram_map, prep);
            if (err != ForkPlanError::Ok) {
                expect(false, "stream prepare step " + std::to_string(step),
                       fork_plan_error_name(err));
                all_ok = false;
                break;
            }
            std::string ae;
            if (!apply_fork_commit(f, prep, engram_map, &ae)) {
                expect(false, "stream commit step " + std::to_string(step), ae);
                all_ok = false;
                break;
            }
            std::string art = verify_artifacts(f);
            if (!art.empty()) {
                expect(false, "stream fork artifacts step " + std::to_string(step), art);
                all_ok = false;
                break;
            }
            const uint32_t E = prep.walk.emitted_count;
            std::vector<uint32_t> stoks;
            for (uint32_t i = 0; i < E; ++i) {
                if (!serial_step(serial, cfg, engram_map)) break;
                stoks.push_back(serial.seq.history.at(serial.seq.processed));
            }
            bool tok_ok = stoks.size() == E;
            for (uint32_t i = 0; tok_ok && i < E; ++i)
                if (stoks[i] != prep.walk.emitted_tokens[i]) tok_ok = false;
            if (!tok_ok) {
                expect(false, "stream fork vs serial tokens step " + std::to_string(step),
                       std::string("scenario=") + cname);
                all_ok = false;
                break;
            }
            std::string sd = compare_models(f, serial, false);
            if (!sd.empty()) {
                expect(false, "stream fork vs serial state step " + std::to_string(step),
                       sd + " scenario=" + cname);
                all_ok = false;
                break;
            }
            std::string sa = verify_artifacts(serial);
            if (!sa.empty()) {
                expect(false, "stream serial artifacts step " + std::to_string(step), sa);
                all_ok = false;
                break;
            }
            LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
            std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                         le.draft_tokens.begin() + le.drafts);
            SeqModel l = linear_state;
            LinearResult lr = linear_verify(l, drafts, cfg, engram_map);
            bool ltok = lr.ok && lr.emitted.size() == E;
            for (uint32_t i = 0; ltok && i < E; ++i)
                if (lr.emitted[i] != prep.walk.emitted_tokens[i]) ltok = false;
            if (!ltok) {
                expect(false, "stream fork vs linear tokens step " + std::to_string(step),
                       std::string("scenario=") + cname);
                all_ok = false;
                break;
            }
            /* Adaptive policy fields are path-width dependent (observe(rows,emitted));
             * differential compares memory/token state and checks each path's policy
             * against its own production observe rule. */
            std::string ld = compare_models(f, l, false);
            if (!ld.empty()) {
                expect(false, "stream fork vs linear state step " + std::to_string(step),
                       ld + " scenario=" + cname);
                all_ok = false;
                break;
            }
            if (!(policy_matches(f.seq, policy_base, prep.plan.rows,
                                 prep.walk.valid_rows) &&
                  policy_matches(l.seq, linear_policy_base, lr.rows, lr.valid_rows))) {
                expect(false, "stream observe policy step " + std::to_string(step),
                       std::string("scenario=") + cname);
                all_ok = false;
                break;
            }
            for (uint32_t i = 0; i < E; ++i) {
                fork_stream.push_back(prep.walk.emitted_tokens[i]);
                serial_stream.push_back(stoks[i]);
            }
            ++passes;
            tokens_total += E;
            const bool rf = prep.plan.shared_len == 0 ||
                            prep.walk.accepted_drafts >= prep.plan.shared_len;
            if (rf) ++reached_fork;
            if (prep.walk.accepted_branch == 0) ++branch_a;
            if (prep.walk.accepted_branch == 1) ++branch_b;
            fork = std::move(f);
            linear_state = std::move(l);
        }
        expect(all_ok && fork_stream == serial_stream && !fork_stream.empty(),
               sampled ? "sampled stream fork == serial tokens/state over steps"
                       : "greedy stream fork == serial tokens/state over steps",
               "tokens=" + std::to_string(fork_stream.size()) + " processed=" +
                   std::to_string(fork.seq.processed) + " passes=" +
                   std::to_string(passes));
        expect(fork.seq.processed > (sampled ? 256u : 256u),
               "stream crosses 256-token page boundary",
               "processed=" + std::to_string(fork.seq.processed));
        std::string fd = compare_models(fork, serial, false);
        expect(fd.empty(), "stream final fork == serial state", fd);
        expect(tokens_total > passes,
               "stream commits >1 token per verification pass",
               "tokens=" + std::to_string(tokens_total) + " passes=" +
                   std::to_string(passes) + " reached_fork=" +
                   std::to_string(reached_fork) + " A=" + std::to_string(branch_a) +
                   " B=" + std::to_string(branch_b));
        if (reached_fork)
            expect(tokens_total > reached_fork,
                   "stream commits >1 token per traversed branch decision",
                   "commits_per_reached_fork=" +
                       std::to_string(double(tokens_total) / double(reached_fork)));
    }
}

void test_cost_accounting(const std::vector<uint32_t> &engram_map) {
    std::printf("== cost accounting: width, unique expert loads, rollback, scales ==\n");
    SampleParams sp{};
    sp.temperature = 0.f;
    sp.eos_token_id = 0;
    sp.flags = 1;
    HostConfig cfg;
    DraftScenario sc; sc.shared_len = 2; sc.lenA = 3; sc.lenB = 2; sc.correct_branch = 0;
    SeqModel base = make_base(51, 126, sp, cfg, engram_map);
    SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
    SeqModel f = base;
    ForkPrepared prep;
    expect(prepare_fork(f, in, cfg, engram_map, prep) == ForkPlanError::Ok,
           "cost plan prepare");
    const SingleForkPlan &p = prep.plan;
    uint32_t used_before = (base.seq.processed + kWindow - 1) / kWindow;
    uint32_t overlay_pages = f.slot.pool.live_count() - used_before;
    std::vector<uint32_t> fork_rows(p.rows);
    for (uint32_t r = 0; r < p.rows; ++r) fork_rows[r] = r;
    ExpertCost uf = unique_experts(prep.works, fork_rows);
    std::vector<RowWork> lin_works;
    LinearEquivalent le = linear_equivalent(p, prep.walk);
    SeqModel l = base;
    std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                 le.draft_tokens.begin() + le.drafts);
    LinearResult lr = linear_verify(l, drafts, cfg, engram_map, &lin_works);
    std::vector<uint32_t> lin_rows(lin_works.size());
    for (uint32_t r = 0; r < lin_rows.size(); ++r) lin_rows[r] = r;
    ExpertCost ul = unique_experts(lin_works, lin_rows);
    std::vector<uint32_t> path_a, path_b;
    for (uint32_t r = 0; r <= p.branch[0].leaf_row; ++r) path_a.push_back(r);
    for (uint32_t r = 0; r <= p.fork_row; ++r) path_b.push_back(r);
    for (uint32_t r = p.branch[1].base_row; r <= p.branch[1].leaf_row; ++r)
        path_b.push_back(r);
    ExpertCost ua = unique_experts(prep.works, path_a);
    ExpertCost ub = unique_experts(prep.works, path_b);
    std::printf("  plan rows=%u valid_rows=%u rejected=%u accepted_branch=%u\n",
                p.rows, prep.walk.valid_rows, p.rows - prep.walk.valid_rows,
                prep.walk.accepted_branch);
    std::printf("  verification width: fork V=%u; linear-equivalent V=%u (E=%zu)\n",
                p.rows, lr.rows, lr.emitted.size());
    std::printf("  unique expert loads (40 layers x 384 experts x top6): "
                "fork=%u linear=%u pathA=%u pathB=%u separate_sum=%u\n",
                uf.unique_loads, ul.unique_loads, ua.unique_loads, ub.unique_loads,
                ua.unique_loads + ub.unique_loads);
    std::printf("  job rows (layer-expert-row slots): fork=%u linear=%u\n",
                uf.job_rows, ul.job_rows);
    std::printf("  overlay scratch pages=%u x HM_KV_PAGE_BYTES=%u -> %llu bytes; "
                "base used_pages=%u live_after_prepare=%u\n",
                overlay_pages, unsigned(HM_KV_PAGE_BYTES),
                (unsigned long long)overlay_pages * (unsigned long long)HM_KV_PAGE_BYTES,
                used_before, f.slot.pool.live_count());
    std::printf("  production buffers: kSpecSnapWinBytes=%zu kJournalBytes=%zu "
                "kSpecSnapCompBytes=%zu kSpecSnapCompSaveOff=%zu kSpecSnapBytes=%zu\n",
                size_t(kSpecSnapWinBytes), size_t(kJournalBytes),
                size_t(kSpecSnapCompBytes), size_t(kSpecSnapCompSaveOff),
                size_t(kSpecSnapBytes));
    std::printf("  rollback map: fork rejected_rows=%u ring_restore_rows=%u "
                "comp_replay_rows=%u prefix=%u\n",
                p.rows - prep.walk.valid_rows, prep.map.ring_restore_count,
                prep.map.comp_replay_count, prep.map.ngram_rows);
    /* Analytic commits-per-pass formula and threshold conditions. */
    auto expected_commits = [](double p_acc, double q, double b, int s, int L) {
        double sum = 0.0, pk = 1.0;
        for (int k = 0; k <= s; ++k) { sum += pk; pk *= p_acc; }
        double A = 0.0, bp = 1.0;
        for (int j = 1; j <= L - 1; ++j) { A += bp; bp *= b; }
        A += bp; /* bonus reach probability */
        double ps = 1.0;
        for (int i = 0; i < s; ++i) ps *= p_acc;
        return sum + ps * q * A;
    };
    std::printf("  analytic E[commits/pass] = sum_{k=0..s} p^k + p^s q A(b,L)\n");
    for (int s : {0, 2}) for (int L : {1, 2}) {
        for (double p_acc : {0.5, 0.8}) for (double b : {0.5, 0.8}) for (double q : {0.25, 0.5, 0.8}) {
            double E = expected_commits(p_acc, q, b, s, L);
            if ((s == 0 && L == 1) || (s == 2 && L == 2 && p_acc == 0.8 && b == 0.8))
                std::printf("    s=%d L=%d p=%.1f b=%.1f q=%.2f -> E=%.3f %s\n", s, L,
                            p_acc, b, q, E, E > 1.0 ? ">1" : "<=1");
        }
    }
    /* Row-only threshold for a symmetric single-token fork vs one linear draft. */
    double r_lo = double(uf.unique_loads) / double(ul.unique_loads);
    double r_hi = double(p.rows) / double(lr.rows);
    std::printf("  cost proxy C=V+lambda*U: fork V=%u U=%u; linear V=%u U=%u; "
                "C_f/C_l in [%.3f, %.3f] (lambda->inf .. lambda=0)\n",
                p.rows, uf.unique_loads, lr.rows, ul.unique_loads, r_lo, r_hi);
    double p_acc = 0.8, base_trunk = (1.0 + p_acc + p_acc * p_acc) / (p_acc * p_acc);
    double need_extra = (1.2 - 1.0) * base_trunk;
    std::printf("  threshold s=2,b=1,q_linear=0,p=0.8: r=1.2 needs "
                "qA*3+qB*2 > %.3f (measured path expert mix sets r)\n", need_extra);
    std::printf("  row-only threshold (s=0,L=1): fork V=3 vs linear V=2; "
                "fork better iff q_fork > 0.5 + 1.5*q_linear (q_linear<1/3)\n");
    double q_lin = 0.2;
    double q_req = 0.5 + 1.5 * q_lin;
    std::printf("    example q_linear=%.2f requires q_fork>%.2f; "
                "q_fork is a probability in [0,1] -> %s\n",
                q_lin, q_req, (q_req > 1.0 ? "impossible" : "possible"));
    std::printf("  3x row-efficiency bound: fork max emitted = s+max(L)+1, "
                "V = 1+s+LA+LB => max emitted/V < 1; row-normalized 3x impossible "
                "by single fork alone without accepting >3 tokens per target row or "
                "reducing verification width/expert cost.\n");
    (void)lr;
    (void)le;
    (void)ua;
    (void)ub;
}

void test_eos_and_max_tokens_differential(const std::vector<uint32_t> &engram_map) {
    std::printf("== EOS and max_tokens differential controls ==\n");
    for (bool sampled : {false, true}) {
        SampleParams sp{};
        sp.temperature = sampled ? 0.7f : 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0xE05ULL;
        sp.max_tokens = 0;
        sp.eos_token_id = 1;
        sp.flags = 1;
        HostConfig cfg;
        cfg.sampled = sampled;
        SeqModel base = make_base(9, 127, sp, cfg, engram_map);
        DraftScenario sc;
        sc.shared_len = 1; sc.lenA = 2; sc.lenB = 2; sc.correct_branch = 0; sc.step_id = 1;
        for (uint32_t eos_at : {0u, 1u, 2u, 3u}) {
            cfg.force_eos_emit = base.seq.emitted + eos_at;
            SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
            SeqModel f = base;
            ForkPrepared prep;
            ForkPlanError err = prepare_fork(f, in, cfg, engram_map, prep);
            expect(err == ForkPlanError::Ok, "EOS@emit=" + std::to_string(eos_at) + " prepare");
            if (err != ForkPlanError::Ok) continue;
            bool is_eos = prep.walk.reason == ForkStopReason::Eos || prep.walk.eos;
            bool expect_eos = eos_at < prep.walk.emitted_count; /* forced token emitted */
            expect(is_eos == expect_eos || !expect_eos,
                   "EOS@emit=" + std::to_string(eos_at) + " stop reason",
                   "emitted=" + std::to_string(prep.walk.emitted_count) +
                       " reason=" + std::to_string(int(prep.walk.reason)));
            apply_fork_commit(f, prep, engram_map);
            expect(verify_artifacts(f).empty(), "EOS fork artifacts");
            LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
            SeqModel l = base;
            std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                         le.draft_tokens.begin() + le.drafts);
            LinearResult lr = linear_verify(l, drafts, cfg, engram_map);
            bool tok_ok = lr.ok && lr.emitted.size() == prep.walk.emitted_count;
            for (uint32_t i = 0; tok_ok && i < lr.emitted.size(); ++i)
                if (lr.emitted[i] != prep.walk.emitted_tokens[i]) tok_ok = false;
            expect(tok_ok, "EOS@emit=" + std::to_string(eos_at) + " fork vs linear tokens");
            if (tok_ok) {
                bool policy_cmp = lr.rows > 1 && !(lr.rows == 2 && lr.valid_rows == 2);
                std::string d = compare_models(f, l, policy_cmp);
                expect(d.empty(), "EOS@emit=" + std::to_string(eos_at) + " fork vs linear state", d);
                if (d.empty() && !policy_cmp)
                    expect(policy_matches(f.seq, base.seq, prep.plan.rows, prep.walk.valid_rows) &&
                           policy_matches(l.seq, base.seq, lr.rows, lr.valid_rows),
                           "EOS@emit=" + std::to_string(eos_at) + " observe policy");
            }
        }
        /* max_tokens cuts after 2 emitted tokens. */
        cfg.force_eos_emit = UINT32_MAX;
        sp.eos_token_id = 0;
        sp.max_tokens = 2;
        base = make_base(9, 127, sp, cfg, engram_map);
        SingleForkInput in = build_proposal(base, sc, cfg, engram_map);
        SeqModel f = base;
        ForkPrepared prep;
        ForkPlanError err = prepare_fork(f, in, cfg, engram_map, prep);
        expect(err == ForkPlanError::Ok && prep.walk.emitted_count == 2 &&
               prep.walk.reason == ForkStopReason::MaxTokens,
               "max_tokens=2 walk cutoff", fork_plan_error_name(err));
        if (err == ForkPlanError::Ok) {
            apply_fork_commit(f, prep, engram_map);
            expect(verify_artifacts(f).empty(), "max_tokens fork artifacts");
            LinearEquivalent le = linear_equivalent(prep.plan, prep.walk);
            SeqModel l = base;
            std::vector<uint32_t> drafts(le.draft_tokens.begin(),
                                         le.draft_tokens.begin() + le.drafts);
            LinearResult lr = linear_verify(l, drafts, cfg, engram_map);
            bool tok_ok = lr.ok && lr.emitted.size() == prep.walk.emitted_count;
            for (uint32_t i = 0; tok_ok && i < lr.emitted.size(); ++i)
                if (lr.emitted[i] != prep.walk.emitted_tokens[i]) tok_ok = false;
            expect(tok_ok, "max_tokens fork vs linear tokens");
            bool policy_cmp = lr.ok && lr.rows > 1 && !(lr.rows == 2 && lr.valid_rows == 2);
            std::string d = lr.ok ? compare_models(f, l, policy_cmp) : "linear failed";
            expect(d.empty(), "max_tokens fork vs linear state", d);
            if (d.empty() && lr.ok && !policy_cmp)
                expect(policy_matches(f.seq, base.seq, prep.plan.rows, prep.walk.valid_rows) &&
                       policy_matches(l.seq, base.seq, lr.rows, lr.valid_rows),
                       "max_tokens observe policy");
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    std::printf("D92 single-fork host differential\n");
    std::vector<uint32_t> engram_map;
    init_engram_map(engram_map);
    test_plan_and_walk_controls();
    test_single_step_differential(engram_map);
    test_eos_and_max_tokens_differential(engram_map);
    test_negative_controls(engram_map);
    test_stream_differential(engram_map);
    test_cost_accounting(engram_map);
    std::printf("\n%s (%d failure%s)\n", g_fails ? "FAILURES PRESENT" : "all checks passed",
                g_fails, g_fails == 1 ? "" : "s");
    return g_fails ? 1 : 0;
}
