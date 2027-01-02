#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

constexpr uint32_t kVocab = 129280u;
constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kTopK = 6;
constexpr uint32_t kWindow = 128u;
constexpr uint32_t kPageTokens = 128u;
constexpr uint32_t kCandidateKeys = 16384u;
constexpr uint32_t kSelectTile = 1024u;
constexpr uint32_t kDspine2Block = 8u;
constexpr uint32_t kDspine2Slots = 16u;
constexpr uint32_t kDspine2Pass1TopK = 1024u;
constexpr uint32_t kDspine2HybridMaxRows = 16u;
constexpr uint32_t kDspine2HybridMaxDrafts = kDspine2HybridMaxRows - 1u;
constexpr uint32_t kSpecMaxDrafts = 512u;
constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1u;
constexpr uint32_t kSpecBatchRows = 576u;
constexpr uint32_t kMaxRows = 8192u;
constexpr uint32_t kAttnBatchRows = kMaxRows / 2u;
constexpr uint32_t kContextMax = 1048576u;
constexpr size_t kRdmaInlineMaxBytes = 96u;
constexpr size_t kArgHostBufBytes = size_t(kMaxRows) * 2u * sizeof(uint32_t);
constexpr size_t kDecodeMetaOff = 8192u;
constexpr size_t kSeqPageTableTmpBytes = size_t(64u) * 8192u * 4u;
constexpr size_t kIndexLogitsBytes = 128u << 20;
constexpr size_t kIndexScratchBytes = 36u << 20;

constexpr size_t kDspine2MaxP1 = size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxTail = size_t(kDspine2Slots) * (kDspine2Block - 1u) * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxScores = size_t(kDspine2Slots) * kDspine2Pass1TopK;
constexpr size_t kDspine2PktBytes = kDspine2MaxP1 * (sizeof(uint32_t) + sizeof(float));
constexpr size_t kDspine2IdsBytes = kDspine2MaxP1 * sizeof(uint32_t);
constexpr size_t kDspine2ValsBytes = kDspine2MaxP1 * sizeof(float);
constexpr size_t kDspine2TailIdsBytes = kDspine2MaxTail * sizeof(uint32_t);
constexpr size_t kDspine2ScoresBytes = kDspine2MaxScores * sizeof(float);
constexpr size_t kDspine2HostStageBytes =
    kDspine2PktBytes + kDspine2IdsBytes + kDspine2ValsBytes +
    2u * kDspine2TailIdsBytes + kDspine2ScoresBytes;

enum Status : uint32_t {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_CAPACITY = 2,
    HM_ENGINE_E_PROTOCOL = 3,
};

struct FailCounter {
    int checks = 0;
    int fails = 0;
    void check(bool cond, const char *expr, int line) {
        ++checks;
        if (!cond) {
            ++fails;
            std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        }
    }
};
FailCounter g_t;
#define CHECK(expr) g_t.check(static_cast<bool>(expr), #expr, __LINE__)

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        return mix64(z);
    }
    double uniform01() {
        return double(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct TokenHistory {
    static constexpr uint32_t capacity = 65536u;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint64_t key = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void grow(uint32_t slot, bool index) {
        if (tokens.empty()) {
            tokens.reserve(capacity);
            if (index) {
                previous.reserve(capacity);
                latest.resize(capacity, 0u);
            }
        }
        const uint32_t sz = std::bit_ceil(std::max<uint32_t>(kWindow, slot + 1u));
        tokens.resize(sz, 0u);
        if (!latest.empty()) previous.resize(sz, 0u);
    }
    void append(uint32_t token, bool index = true) {
        const uint32_t pos = end, slot = pos % capacity;
        if (slot >= tokens.size()) grow(slot, index);
        tokens[slot] = token;
        ++end;
        if (previous.empty()) return;
        constexpr uint64_t p = 131071ULL;
        key = key * p + token;
        if (pos - begin >= 4u) key -= uint64_t(at(pos - 4u)) * (p * p * p * p);
        if (pos - begin < 3u) return;
        uint32_t &head = latest[mix64(key) % capacity];
        previous[slot] = head;
        head = end;
    }
    void scrub() {
        std::fill(tokens.begin(), tokens.end(), 0u);
        std::fill(previous.begin(), previous.end(), 0u);
        std::fill(latest.begin(), latest.end(), 0u);
        tokens.clear();
        previous.clear();
        latest.clear();
        end = begin = 0;
        key = 0;
    }
};

// Mirrors kernels/runtime/src/math.cpp::engram_comp_id / eng_hist_step / eng_hist_rollback.
int64_t engram_comp_id(uint32_t token_id, bool valid, const uint32_t *map) {
    return (valid && token_id < kVocab) ? int64_t(map[token_id]) : int64_t(map[2]);
}

void eng_hist_step(int64_t hist[3], int64_t comp) {
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = comp;
}

void eng_hist_rollback(int64_t hist[3], const int64_t snap[3], const uint32_t *tokens,
                       const uint8_t *valid, uint32_t valid_rows, const uint32_t *map) {
    hist[0] = snap[0];
    hist[1] = snap[1];
    hist[2] = snap[2];
    for (uint32_t r = 0; r < valid_rows; ++r)
        eng_hist_step(hist, engram_comp_id(tokens[r], valid[r] != 0u, map));
}

// Mirrors kernels/runtime/src/runtime_internal.hpp::index_stride / index_chunk_rows / index_chunk_step.
unsigned index_stride(unsigned groups, unsigned cr) {
    return (groups * cr + kPageTokens - 1u) / kPageTokens;
}

unsigned select_tile_count(unsigned width) {
    return (width + kSelectTile - 1u) / kSelectTile;
}

size_t select_scratch_bytes(unsigned m, unsigned n, bool compact) {
    if (!m || m > 65535u || !n || n > kContextMax) return 0u;
    const unsigned width = compact ? std::min(n, kCandidateKeys) : n;
    const unsigned blocks = (n + 7u) / 8u;
    const unsigned bins = select_tile_count(width) * 256u;
    const unsigned words = 2u + (compact ? bins : std::max(bins, blocks + select_tile_count(blocks) * 256u));
    return size_t(m) * size_t(words) * sizeof(uint32_t);
}

uint32_t index_chunk_rows(uint32_t n, bool compact, unsigned cr = 1u) {
    if (!n || (cr != 1u && cr != 2u) || n > kContextMax / cr) return 0u;
    const uint32_t width = compact ? std::min(n, kCandidateKeys) : n;
    const size_t scratch = select_scratch_bytes(1u, n, compact);
    if (!scratch) return 0u;
    return uint32_t(std::min<size_t>({kAttnBatchRows,
                                      kSeqPageTableTmpBytes / (4u * index_stride(n, cr)),
                                      kIndexLogitsBytes / (size_t(width) * 4u),
                                      kIndexScratchBytes / scratch}));
}

unsigned index_chunk_step(unsigned count, unsigned cap) {
    if (!count || !cap) return 0u;
    const unsigned n_chunks = 1u + (count - 1u) / cap;
    return 1u + (count - 1u) / n_chunks;
}

// Mirrors kernels/hip/index.hip::select_scores launch count when maxima != nullptr and compact == false.
unsigned select_scores_launches(unsigned m, unsigned n, unsigned target_wgps = 20u) {
    const bool streaming =
        n <= 40960u ||
        (n <= 65536u + 512u && 5u * m >= target_wgps) ||
        (n <= 131072u + 512u && 10u * m >= 3u * target_wgps) ||
        2u * m >= target_wgps;
    return streaming ? 1u : 22u;
}

// Mirrors kernels/runtime/src/spec.cpp::ngram_draft_extended.
uint32_t ngram_draft_extended(const TokenHistory &h, uint32_t anchor, const uint32_t *drafts,
                              uint32_t k_ds, uint32_t *out_ext, uint32_t max_ext, uint32_t minimum) {
    if (!max_ext || !k_ds || k_ds > kDspine2Block || !drafts || !out_ext ||
        h.previous.empty() || h.latest.empty() || h.end <= h.begin || h.end - h.begin < 5u)
        return 0;
    const uint32_t min_probe = std::max<uint32_t>(4u, minimum);
    const bool has_anchor = (h.at(h.end - 1u) == anchor);
    uint32_t ext[1u + kDspine2Block];
    uint32_t ext_len = 0;
    if (!has_anchor) {
        if (anchor >= kVocab) return 0;
        ext[ext_len++] = anchor;
    }
    for (uint32_t i = 0; i < k_ds; ++i) {
        if (drafts[i] >= kVocab) return 0;
        ext[ext_len++] = drafts[i];
    }
    auto v_at = [&](uint32_t pos) -> uint32_t {
        return pos < h.end ? h.at(pos) : ext[pos - h.end];
    };
    const uint32_t v_end = h.end + ext_len;
    const uint32_t first = std::max(h.begin, h.end > h.capacity ? h.end - h.capacity : 0u);
    if (v_end - first < min_probe) return 0;

    uint32_t best_eff = 0, best_cont = 0, best_avail = 0;
    constexpr uint64_t p_mul = 131071ULL;
    for (int j = int(k_ds) - 1; j >= 0; --j) {
        const uint32_t d_pos = h.end + (has_anchor ? uint32_t(j + 1) : uint32_t(j + 2));
        if (d_pos - first < 4u) continue;
        const uint32_t overlap = v_end - d_pos;
        uint64_t key = 0;
        for (uint32_t t = 0; t < 4u; ++t) key = key * p_mul + v_at(d_pos - 4u + t);
        uint32_t p = h.latest[mix64(key) % h.capacity];
        for (int probe = 0; probe < 64; ++probe) {
            if (p < first + 4u) break;
            if (p < h.end && h.end - p >= 6u && h.end - p > overlap) {
                bool agreed = true;
                for (uint32_t m = 0; m < overlap; ++m) {
                    if (h.at(p + m) != ext[d_pos - h.end + m]) {
                        agreed = false;
                        break;
                    }
                }
                if (agreed) {
                    uint32_t n = 0;
                    while (n < 12u && p - first > n && d_pos - first > n &&
                           h.at(p - 1u - n) == v_at(d_pos - 1u - n))
                        ++n;
                    const uint32_t eff_n = n + overlap;
                    const uint32_t cont = p + overlap;
                    const uint32_t avail = h.end - cont;
                    if (n >= 4u && eff_n >= min_probe &&
                        (eff_n > best_eff || (eff_n == best_eff && avail > best_avail))) {
                        best_eff = eff_n;
                        best_cont = cont;
                        best_avail = avail;
                        if (best_eff >= 12u && best_avail >= max_ext) break;
                    }
                }
            }
            p = h.previous[(p - 1u) % h.capacity];
        }
        if (best_eff >= 12u && best_avail >= max_ext) break;
    }
    if (!best_eff) return 0;
    const uint32_t cap = best_eff >= 10u ? kSpecMaxDrafts : best_eff >= 6u ? 48u : 24u;
    const uint32_t count = std::min({max_ext, cap, best_avail});
    for (uint32_t m = 0; m < count; ++m) {
        const uint32_t tok = h.at(best_cont + m);
        if (tok >= kVocab) return m;
        out_ext[m] = tok;
    }
    return count;
}

// Mirrors kernels/runtime/src/dspine2.cpp::dspine2_stream_min_cum_prob.
double dspine2_stream_min_cum_prob(double base_min_cum_prob, uint32_t active_streams) {
    if (!(base_min_cum_prob > 0.0) || !std::isfinite(base_min_cum_prob)) return 0.0;
    const double clamped_base = std::min(base_min_cum_prob, 1.0);
    if (active_streams <= 1u) return clamped_base;
    constexpr double kAlphaIntra = 0.5303;
    constexpr double kSharedExpertsEq = 14505089344.0 / (double(kLayers) * 18800640.0);
    constexpr double kStepP = (double(kTopK) * (1.0 - kAlphaIntra)) / double(kExperts);
    auto u_batch = [](uint32_t s, double m) {
        const double u_seq =
            double(kExperts) - (double(kExperts) - double(kTopK)) * std::pow(1.0 - kStepP, m - 1.0);
        return double(kExperts) * (1.0 - std::pow(1.0 - u_seq / double(kExperts), double(s)));
    };
    auto theta = [&](uint32_t s) {
        const double u1 = u_batch(s, 4.0);
        const double u2 = u_batch(s, 5.0);
        return (u2 - u1) / (kSharedExpertsEq + u2);
    };
    const double t1 = theta(1u);
    double best = t1;
    const uint32_t lim = std::min<uint32_t>(active_streams, kDspine2Slots);
    for (uint32_t s = 2u; s <= lim; ++s) best = std::max(best, theta(s));
    return std::min(1.0, clamped_base * (best / t1));
}

// Mirrors kernels/runtime/src/dspine2.cpp::dspine2_merge_topk.
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    std::vector<uint64_t> keys, keep_buf, tmp_buf, bnd_buf;
    const size_t max_in = 3u * size_t(k_per_rank);
    keys.reserve(max_in);
    keep_buf.reserve(k_out);
    tmp_buf.reserve(k_out);
    bnd_buf.reserve(max_in);
    uint32_t hist[2048];
    for (uint32_t r = 0; r < rows; ++r) {
        keys.clear();
        bool high_id = false;
        uint32_t or_id = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                const uint32_t id = ids[i];
                const float v = vals[i];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                if (id >= 0x80000000u) {
                    high_id = true;
                    break;
                }
                or_id |= id;
                keys.push_back(pack_key(v, id));
            }
            if (high_id) break;
        }
        if (high_id) {
            struct Entry { float val; uint32_t id; };
            std::vector<Entry> fb;
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i)
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i])) fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + long(keep), fb.end(), cmp);
            if (ordered) std::sort(fb.begin(), fb.begin() + long(keep), cmp);
            for (size_t i = 0; i < keep; ++i) {
                out_ids[size_t(r) * k_out + i] = fb[i].id;
                out_vals[size_t(r) * k_out + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }
        const size_t n_valid = keys.size();
        const size_t keep = std::min<size_t>(k_out, n_valid);
        keep_buf.clear();
        if (keep == n_valid) {
            keep_buf.assign(keys.begin(), keys.end());
        } else if (keep > 0u && n_valid <= 64u) {
            std::nth_element(keys.begin(), keys.begin() + long(keep), keys.end());
            keep_buf.assign(keys.begin(), keys.begin() + long(keep));
        } else if (keep > 0u) {
            std::memset(hist, 0, sizeof(hist));
            for (uint64_t k : keys) ++hist[k >> 53];
            size_t acc = 0;
            uint32_t cut_b = 0;
            for (; cut_b < 2048u; ++cut_b) {
                if (acc + hist[cut_b] >= keep) break;
                acc += hist[cut_b];
            }
            const size_t need_bnd = keep - acc;
            bnd_buf.clear();
            for (uint64_t k : keys) {
                const uint32_t b = uint32_t(k >> 53);
                if (b < cut_b) keep_buf.push_back(k);
                else if (b == cut_b) bnd_buf.push_back(k);
            }
            if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                std::nth_element(bnd_buf.begin(), bnd_buf.begin() + long(need_bnd - 1u), bnd_buf.end());
                if (!ordered) {
                    const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                    size_t added = 0;
                    for (uint64_t k : keys) {
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                    for (uint64_t k : keys) {
                        if (added == need_bnd) break;
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + long(need_bnd));
                }
            } else {
                keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + long(need_bnd));
            }
        }
        if (ordered && keep > 1u) {
            if (keep <= 64u || or_id >= (1u << 18)) {
                std::sort(keep_buf.begin(), keep_buf.end());
            } else {
                tmp_buf.resize(keep);
                uint64_t *src = keep_buf.data();
                uint64_t *dst = tmp_buf.data();
                auto pass = [&](unsigned shift, unsigned bits) {
                    const uint32_t buckets = 1u << bits;
                    const uint64_t mask = uint64_t(buckets - 1u);
                    uint32_t cnt[2048];
                    std::memset(cnt, 0, buckets * sizeof(uint32_t));
                    for (size_t i = 0; i < keep; ++i) ++cnt[(src[i] >> shift) & mask];
                    uint32_t off = 0;
                    for (uint32_t b = 0; b < buckets; ++b) {
                        uint32_t c = cnt[b];
                        cnt[b] = off;
                        off += c;
                    }
                    for (size_t i = 0; i < keep; ++i) {
                        uint64_t k = src[i];
                        dst[cnt[(k >> shift) & mask]++] = k;
                    }
                    std::swap(src, dst);
                };
                pass(1u, 9u);
                pass(10u, 9u);
                pass(32u, 11u);
                pass(43u, 11u);
                pass(54u, 10u);
                if (src != keep_buf.data()) std::memcpy(keep_buf.data(), src, keep * sizeof(uint64_t));
            }
        }
        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(keep_buf[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
}

struct SparseQ {
    std::vector<uint32_t> ids;
    std::vector<double> probs;
};

struct RowPlan {
    uint32_t seq_id = 0, abs_pos = 0, token_id = 0, kind = 0, slot_index = 0;
    uint32_t image_embed_row = UINT32_MAX, flags = 0;
};

struct SlotMeta {
    uint32_t seq_id = 0, pos = 0, token_count = 0, kind = 0, flags = 0;
    uint32_t max_tokens = 0, spec_enabled = 1, draft_source = 0;
    bool deferred = false;
};

struct StepPlan {
    uint64_t step_id = 0;
    uint32_t spec_verify = 0, flags = 0;
    std::vector<SlotMeta> slots;
    std::vector<RowPlan> rows;
    uint32_t spec_drafts[kSpecBatchRows]{};
};

struct SeqModel {
    uint32_t seq_id = 0, processed = 0, emitted = 0, max_tokens = 0;
    uint32_t pending_draft_count = 0;
    uint32_t pending_drafts[kSpecBatchRows]{};
    std::vector<SparseQ> pending_q_sparse;
    TokenHistory history;
    int64_t eng_hist[3] = {-1, -1, -1};
    std::vector<uint32_t> pages;
    std::vector<uint32_t> window_ring;
    std::vector<float> comp_state;
};

bool valid_spec_batch(const StepPlan &plan) {
    const size_t n = plan.slots.size();
    if (n < 2 || n > 16 || plan.rows.size() > kSpecBatchRows) return false;
    uint32_t base = 0, decodes = 0, prefills = 0;
    for (unsigned i = 0; i < n; ++i) {
        const auto &slot = plan.slots[i];
        if (slot.kind == 3 && !slot.token_count) continue;
        if (!slot.token_count || slot.token_count > plan.rows.size() - base ||
            uint64_t(slot.pos) + slot.token_count > kContextMax)
            return false;
        if (slot.kind == 1) {
            if (++prefills > 1) return false;
        } else if (slot.kind || slot.token_count > kSpecMaxRows || ++decodes > 16) {
            return false;
        }
        for (unsigned j = 0; j < slot.token_count; ++j) {
            const auto &row = plan.rows[base + j];
            bool emit = !slot.kind || ((slot.flags & 1u) && j + 1u == slot.token_count);
            if (row.seq_id != slot.seq_id || row.slot_index != i || row.kind ||
                row.flags != (emit ? 3u : 1u) || row.abs_pos != slot.pos + j ||
                row.token_id >= kVocab || (!slot.kind && j && row.token_id != plan.spec_drafts[base + j - 1]))
                return false;
        }
        base += slot.token_count;
    }
    return decodes && base == plan.rows.size();
}

std::vector<double> exact_verify_marginal(const std::vector<double> &p_target,
                                          uint32_t draft_tok, const SparseQ &sq,
                                          bool buggy_drop_residual_clamp = false,
                                          double q_scale_bug = 1.0) {
    const size_t v = p_target.size();
    double qd = 0.0;
    for (size_t i = 0; i < sq.ids.size(); ++i)
        if (sq.ids[i] == draft_tok) { qd = sq.probs[i] * q_scale_bug; break; }
    const double p_accept = (qd > 0.0) ? std::min(1.0, p_target[draft_tok] / qd) : 0.0;
    const double p_reject = 1.0 - p_accept;
    std::vector<double> out(v, 0.0);
    out[draft_tok] += p_accept;
    if (p_reject > 0.0) {
        std::vector<double> res = p_target;
        for (size_t i = 0; i < sq.ids.size(); ++i) {
            const uint32_t tid = sq.ids[i];
            if (tid < v) {
                const double qv = sq.probs[i] * q_scale_bug;
                res[tid] = buggy_drop_residual_clamp ? std::fabs(res[tid] - qv)
                                                     : std::max(0.0, res[tid] - qv);
            }
        }
        const double z = std::accumulate(res.begin(), res.end(), 0.0);
        if (z > 0.0)
            for (size_t t = 0; t < v; ++t) out[t] += p_reject * (res[t] / z);
    }
    return out;
}

double tv_distance(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(a[i] - b[i]);
    return 0.5 * s;
}

uint32_t sample_categorical(const std::vector<double> &probs, Rng &rng) {
    const double u = rng.uniform01();
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

double max_tv_and_chi2_check(const std::vector<double> &p_target, const SparseQ &sq,
                             const char *label, uint32_t draws) {
    std::vector<double> total_marginal(p_target.size(), 0.0);
    double max_cond_tv = 0.0;
    for (size_t i = 0; i < sq.ids.size(); ++i) {
        const double q_mass = sq.probs[i];
        auto m = exact_verify_marginal(p_target, sq.ids[i], sq);
        max_cond_tv = std::max(max_cond_tv, tv_distance(m, p_target));
        for (size_t t = 0; t < p_target.size(); ++t) total_marginal[t] += q_mass * m[t];
    }
    const double total_tv = tv_distance(total_marginal, p_target);
    if (sq.ids.size() == 1u) CHECK(max_cond_tv <= 1.4e-16);
    CHECK(total_tv <= 1.4e-16);

    Rng rng(0xC0DEC0DE12345678ULL ^ uint64_t(std::strlen(label)));
    std::vector<uint64_t> counts(p_target.size(), 0u);
    std::vector<double> residual(p_target.size(), 0.0);
    for (uint32_t n = 0; n < draws; ++n) {
        const uint32_t d_idx = sample_categorical(sq.probs, rng);
        const uint32_t d = sq.ids[d_idx];
        const double qd = sq.probs[d_idx];
        const double u = rng.uniform01();
        uint32_t out_tok = 0;
        if (u * qd < p_target[d]) {
            out_tok = d;
        } else {
            residual = p_target;
            for (size_t j = 0; j < sq.ids.size(); ++j)
                residual[sq.ids[j]] = std::max(0.0, residual[sq.ids[j]] - sq.probs[j]);
            const double z = std::accumulate(residual.begin(), residual.end(), 0.0);
            for (double &v : residual) v /= z;
            out_tok = sample_categorical(residual, rng);
        }
        ++counts[out_tok];
    }
    double chi2 = 0.0;
    double max_err = 0.0;
    for (size_t t = 0; t < p_target.size(); ++t) {
        const double exp_c = double(draws) * p_target[t];
        if (exp_c > 5.0) {
            const double diff = double(counts[t]) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        max_err = std::max(max_err, std::fabs(double(counts[t]) / double(draws) - p_target[t]));
    }
    CHECK(chi2 < 24.322);
    std::printf("TV_CHECK %s cond_tv=%.2e total_tv=%.2e chi2=%.4f max_bin_err=%.5f\n",
                label, max_cond_tv, total_tv, chi2, max_err);
    return total_tv;
}

void test_sampled_and_greedy_tv0() {
    const std::vector<double> p_target = {0.34, 0.22, 0.16, 0.11, 0.07, 0.05, 0.03, 0.02};
    const SparseQ q_dspine = {{0, 1, 3, 5}, {0.50, 0.25, 0.15, 0.10}};
    const SparseQ q_suffix_hit = {{2}, {1.0}};
    const SparseQ q_suffix_rare = {{7}, {1.0}};

    max_tv_and_chi2_check(p_target, q_dspine, "dspine2_prefix", 200000u);
    max_tv_and_chi2_check(p_target, q_suffix_hit, "suffix_boundary_onehot", 200000u);
    max_tv_and_chi2_check(p_target, q_suffix_rare, "suffix_rare_onehot", 200000u);

    for (double pd : {0.0, 1e-12, 0.01, 0.5, 0.999999, 1.0}) {
        const std::vector<double> pb = {pd, (1.0 - pd) * 0.6, (1.0 - pd) * 0.4};
        const SparseQ q1 = {{0}, {1.0}};
        const auto m = exact_verify_marginal(pb, 0u, q1);
        CHECK(tv_distance(m, pb) <= 1.4e-16);
    }

    const auto bad_scale = exact_verify_marginal(p_target, 2u, q_suffix_hit, false, 0.5);
    CHECK(tv_distance(bad_scale, p_target) > 0.05);
    const auto bad_clamp = exact_verify_marginal(p_target, 2u, q_suffix_hit, true, 1.0);
    CHECK(tv_distance(bad_clamp, p_target) > 0.05);

    const std::array<uint32_t, 8> drafts = {10, 20, 30, 40, 50, 60, 70, 80};
    for (uint32_t r = 0; r <= 8u; ++r) {
        std::array<uint32_t, 9> target{};
        for (uint32_t i = 0; i < 9u; ++i)
            target[i] = (i < r) ? drafts[i] : (900u + i);
        std::vector<uint32_t> oracle(target.begin(), target.begin() + long(r + 1u));
        std::vector<uint32_t> emitted;
        for (uint32_t i = 0; i < 9u; ++i) {
            emitted.push_back(target[i]);
            if (i < 8u && target[i] != drafts[i]) break;
        }
        CHECK(emitted == oracle);
    }
    std::printf("TEST_TV0 PASS\n");
}

void test_rollback_all_splits() {
    constexpr uint32_t kP0 = 125u;
    constexpr uint32_t kDs = 4u, kExt = 4u, kRows = 1u + kDs + kExt;
    const std::array<uint32_t, kRows> tokens = {100, 101, 102, 103, 104, 105, 106, 107, 108};

    auto make_initial = []() {
        SeqModel s;
        s.seq_id = 7u;
        s.processed = kP0;
        s.eng_hist[0] = 11;
        s.eng_hist[1] = 22;
        s.eng_hist[2] = 33;
        s.pages.assign(4, UINT32_MAX);
        s.pages[0] = 5u;
        s.window_ring.resize(kWindow, 0u);
        for (uint32_t p = 0; p < kP0; ++p) s.window_ring[p % kWindow] = 1000u + p;
        s.comp_state.assign(4, 1.25f);
        return s;
    };

    auto step_state = [](SeqModel &s, uint32_t pos, uint32_t tok, uint32_t &next_page) {
        s.window_ring[pos % kWindow] = tok;
        s.eng_hist[2] = s.eng_hist[1];
        s.eng_hist[1] = s.eng_hist[0];
        s.eng_hist[0] = int64_t(tok) + 10;
        for (float &f : s.comp_state) f = f * 1.01f + float(tok) * 0.001f;
        const uint32_t pg = pos / kWindow;
        if (s.pages[pg] == UINT32_MAX) s.pages[pg] = next_page++;
    };

    for (uint32_t valid = 1u; valid <= kRows; ++valid) {
        SeqModel ref = make_initial();
        uint32_t ref_next_page = 10u;
        for (uint32_t i = 0; i < valid; ++i) step_state(ref, kP0 + i, tokens[i], ref_next_page);
        ref.processed = kP0 + valid;

        SeqModel cand = make_initial();
        uint32_t cand_next_page = 10u;
        const auto snap_ring = cand.window_ring;
        const auto snap_comp = cand.comp_state;
        const auto snap_pages = cand.pages;
        const std::array<int64_t, 3> snap_hist = {cand.eng_hist[0], cand.eng_hist[1], cand.eng_hist[2]};
        cand.pending_draft_count = kDs + kExt;
        cand.pending_q_sparse.resize(kDs + kExt);
        for (uint32_t i = 0; i < kRows; ++i) step_state(cand, kP0 + i, tokens[i], cand_next_page);

        if (valid < kRows) {
            for (uint32_t i = valid; i < kRows; ++i)
                cand.window_ring[(kP0 + i) % kWindow] = snap_ring[(kP0 + i) % kWindow];
            cand.comp_state = snap_comp;
            cand.eng_hist[0] = snap_hist[0];
            cand.eng_hist[1] = snap_hist[1];
            cand.eng_hist[2] = snap_hist[2];
            for (uint32_t i = 0; i < valid; ++i) step_state(cand, kP0 + i, tokens[i], cand_next_page);
            const uint32_t last_valid_pg = (kP0 + valid - 1u) / kWindow;
            const uint32_t last_pg = (kP0 + kRows - 1u) / kWindow;
            for (uint32_t pg = last_valid_pg + 1u; pg <= last_pg; ++pg) {
                if (snap_pages[pg] == UINT32_MAX) cand.pages[pg] = UINT32_MAX;
            }
        }
        cand.processed = kP0 + valid;
        cand.pending_draft_count = 0u;
        cand.pending_q_sparse.clear();

        CHECK(cand.processed == ref.processed);
        CHECK(cand.window_ring == ref.window_ring);
        CHECK(cand.pages == ref.pages);
        CHECK(cand.eng_hist[0] == ref.eng_hist[0] &&
              cand.eng_hist[1] == ref.eng_hist[1] &&
              cand.eng_hist[2] == ref.eng_hist[2]);
        for (size_t c = 0; c < ref.comp_state.size(); ++c)
            CHECK(std::fabs(cand.comp_state[c] - ref.comp_state[c]) < 1e-6f);
        CHECK(cand.pending_draft_count == 0u && cand.pending_q_sparse.empty());
    }

    SeqModel cand = make_initial();
    uint32_t next_pg = 10u;
    for (uint32_t i = 0; i < kRows; ++i) step_state(cand, kP0 + i, tokens[i], next_pg);
    CHECK(cand.pages[1] != UINT32_MAX);
    std::printf("TEST_ROLLBACK PASS\n");
}

void test_hybrid_suffix_and_tenant_isolation() {
    TokenHistory a;
    const std::vector<uint32_t> pattern = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
    for (uint32_t t : pattern) a.append(t, true);
    for (uint32_t t = 100; t < 112; ++t) a.append(t, true);
    a.append(10, true);
    const uint32_t d_tail[4] = {11, 12, 13, 14};
    uint32_t ext[16]{};
    const std::array<uint32_t, 11> exp_tail = {15, 16, 17, 18, 19, 20, 21, 22, 23, 100, 101};
    uint32_t n = ngram_draft_extended(a, 10u, d_tail, 4u, ext, 11u, 4u);
    CHECK(n == 11u);
    for (uint32_t m = 0; m < n; ++m) CHECK(ext[m] == exp_tail[m]);

    TokenHistory a_no_anchor;
    for (uint32_t t : pattern) a_no_anchor.append(t, true);
    for (uint32_t t = 100; t < 112; ++t) a_no_anchor.append(t, true);
    uint32_t n2 = ngram_draft_extended(a_no_anchor, 10u, d_tail, 4u, ext, 11u, 4u);
    CHECK(n2 == 11u);
    for (uint32_t m = 0; m < n2; ++m) CHECK(ext[m] == exp_tail[m]);

    const uint32_t d_bad[4] = {11, 12, 999, 14};
    CHECK(ngram_draft_extended(a, 10u, d_bad, 4u, ext, 11u, 4u) == 0u);

    TokenHistory b;
    for (uint32_t t = 500; t < 530; ++t) b.append(t, true);
    b.append(10, true);
    CHECK(ngram_draft_extended(b, 10u, d_tail, 4u, ext, 11u, 4u) == 0u);

    a.scrub();
    CHECK(ngram_draft_extended(a, 10u, d_tail, 4u, ext, 11u, 4u) == 0u);

    TokenHistory s_hist;
    for (uint32_t t : pattern) s_hist.append(t, true);
    for (uint32_t t = 200; t < 212; ++t) s_hist.append(t, true);
    s_hist.append(10, true);
    const uint32_t d_short[2] = {11, 12};
    CHECK(ngram_draft_extended(s_hist, 10u, d_short, 2u, ext, 8u, 4u) == 0u);
    const uint32_t d_four[3] = {11, 12, 13};
    CHECK(ngram_draft_extended(s_hist, 10u, d_four, 3u, ext, 8u, 4u) == 8u);
    CHECK(ngram_draft_extended(s_hist, 10u, d_four, 3u, ext, 8u, 6u) == 0u);
    const uint32_t d_six[5] = {11, 12, 13, 14, 15};
    CHECK(ngram_draft_extended(s_hist, 10u, d_six, 5u, ext, 8u, 6u) == 8u);
    CHECK(ext[0] == 16u && ext[7] == 23u);

    TokenHistory w_hist;
    for (uint32_t t : pattern) w_hist.append(t, true);
    for (uint32_t i = 0; i < 65600u; ++i) w_hist.append(1000u + (i % 997u), true);
    w_hist.append(10, true);
    CHECK(ngram_draft_extended(w_hist, 10u, d_tail, 4u, ext, 8u, 4u) == 0u);

    const std::vector<uint32_t> fresh = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41};
    for (uint32_t t : fresh) w_hist.append(t, true);
    for (uint32_t t = 700; t < 712; ++t) w_hist.append(t, true);
    w_hist.append(30, true);
    const uint32_t d_fresh[4] = {31, 32, 33, 34};
    CHECK(ngram_draft_extended(w_hist, 30u, d_fresh, 4u, ext, 5u, 4u) == 5u);
    for (uint32_t m = 0; m < 5u; ++m) CHECK(ext[m] == 35u + m);

    CHECK(ngram_draft_extended(w_hist, 30u, d_fresh, 0u, ext, 5u, 4u) == 0u);
    CHECK(ngram_draft_extended(w_hist, 30u, d_fresh, 9u, ext, 5u, 4u) == 0u);
    CHECK(ngram_draft_extended(w_hist, 30u, d_fresh, 4u, ext, 0u, 4u) == 0u);
    const uint32_t d_oob[4] = {31, kVocab, 33, 34};
    CHECK(ngram_draft_extended(w_hist, 30u, d_oob, 4u, ext, 5u, 4u) == 0u);

    TokenHistory mid;
    mid.append(49, true);
    for (uint32_t t = 50; t <= 62; ++t) mid.append(t, true);
    auto hash4 = [](uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) -> uint32_t {
        constexpr uint64_t p_mul = 131071ULL;
        uint64_t k = 0;
        k = k * p_mul + x0;
        k = k * p_mul + x1;
        k = k * p_mul + x2;
        k = k * p_mul + x3;
        return uint32_t(mix64(k) % TokenHistory::capacity);
    };
    const uint32_t tail_bucket = hash4(52u, 53u, 54u, 55u);
    uint32_t found_collisions = 0;
    for (uint32_t x = 2000u; found_collisions < 65u && x < 20000000u; ++x) {
        if (hash4(900u, 901u, 902u, x) == tail_bucket) {
            mid.append(900u, true);
            mid.append(901u, true);
            mid.append(902u, true);
            mid.append(x, true);
            ++found_collisions;
        }
    }
    CHECK(found_collisions == 65u);
    for (uint32_t t = 800; t < 820; ++t) mid.append(t, true);
    mid.append(49, true);
    const uint32_t d_mid[6] = {50, 51, 52, 53, 54, 55};
    CHECK(ngram_draft_extended(mid, 49u, d_mid, 6u, ext, 6u, 4u) == 6u);
    for (uint32_t m = 0; m < 6u; ++m) CHECK(ext[m] == 56u + m);

    static_assert(kDspine2Block <= kDspine2HybridMaxDrafts);
    const uint32_t k_ds_b[2] = {5u, 4u};
    uint32_t shared_room = kDspine2HybridMaxRows - ((1u + k_ds_b[0]) + (1u + k_ds_b[1]));
    uint32_t granted_ext[2]{};
    for (uint32_t b_idx = 0; b_idx < 2u; ++b_idx) {
        const uint32_t max_e = std::min(shared_room, kDspine2HybridMaxDrafts - k_ds_b[b_idx]);
        granted_ext[b_idx] = std::min(max_e, 4u);
        shared_room -= granted_ext[b_idx];
    }
    CHECK(granted_ext[0] == 4u && granted_ext[1] == 1u);
    CHECK((1u + k_ds_b[0] + granted_ext[0]) + (1u + k_ds_b[1] + granted_ext[1]) == kDspine2HybridMaxRows);

    std::printf("TEST_HYBRID_SUFFIX_AND_ISOLATION PASS\n");
}

void test_resolve_drafts_grow_and_shrink() {
    StepPlan plan;
    plan.step_id = 10u;
    plan.spec_verify = 1u;
    SeqModel s0, s1;
    s0.seq_id = 101u; s0.processed = 20u; s0.emitted = 5u; s0.max_tokens = 100u;
    s1.seq_id = 102u; s1.processed = 30u; s1.emitted = 5u; s1.max_tokens = 100u;

    s0.pending_draft_count = 10u;
    for (uint32_t i = 0; i < 10u; ++i) s0.pending_drafts[i] = 200u + i;
    s0.pending_q_sparse.resize(10u);
    for (uint32_t i = 0; i < 10u; ++i) {
        s0.pending_q_sparse[i].ids = {200u + i};
        s0.pending_q_sparse[i].probs = {1.0};
    }
    s1.pending_draft_count = 2u;
    s1.pending_drafts[0] = 300u;
    s1.pending_drafts[1] = 301u;

    plan.slots.push_back({s0.seq_id, s0.processed, 5u, 0u, 3u, 100u, 1u, 0u, true});
    for (uint32_t j = 0; j < 5u; ++j)
        plan.rows.push_back({s0.seq_id, s0.processed + j, j ? 0u : 111u, 0u, 0u, UINT32_MAX, 3u});
    plan.slots.push_back({s1.seq_id, s1.processed, 7u, 0u, 3u, 100u, 1u, 0u, true});
    for (uint32_t j = 0; j < 7u; ++j)
        plan.rows.push_back({s1.seq_id, s1.processed + j, j ? 0u : 222u, 0u, 1u, UINT32_MAX, 3u});

    const std::array<uint32_t, 2> new_counts = {11u, 3u};
    const std::array<const SeqModel *, 2> seqs = {&s0, &s1};
    std::vector<RowPlan> new_rows;
    uint32_t new_drafts[kSpecBatchRows]{};
    uint32_t old_base = 0u, new_base = 0u;
    for (unsigned i = 0; i < 2u; ++i) {
        auto &slot = plan.slots[i];
        const uint32_t old_c = slot.token_count, new_c = new_counts[i];
        for (uint32_t j = 0; j < std::min(old_c, new_c); ++j) {
            RowPlan rp = plan.rows[old_base + j];
            if (j > 0u) rp.token_id = new_drafts[new_base + j - 1u] = seqs[i]->pending_drafts[j - 1u];
            new_rows.push_back(rp);
        }
        for (uint32_t j = old_c; j < new_c; ++j) {
            const uint32_t tok = seqs[i]->pending_drafts[j - 1u];
            new_rows.push_back({slot.seq_id, slot.pos + j, tok, 0u, i, UINT32_MAX, 3u});
            new_drafts[new_base + j - 1u] = tok;
        }
        slot.token_count = new_c;
        slot.deferred = false;
        old_base += old_c;
        new_base += new_c;
    }
    plan.rows = std::move(new_rows);
    std::copy_n(new_drafts, kSpecBatchRows, plan.spec_drafts);

    CHECK(valid_spec_batch(plan));
    CHECK(plan.rows.size() == 14u);
    CHECK(plan.slots[0].token_count == 11u && plan.slots[1].token_count == 3u);
    CHECK(plan.rows[0].token_id == 111u);
    for (uint32_t j = 1; j < 11u; ++j)
        CHECK(plan.rows[j].token_id == 200u + j - 1u && plan.spec_drafts[j - 1u] == 200u + j - 1u);
    CHECK(plan.rows[11].token_id == 222u && plan.spec_drafts[10] == 0u);
    CHECK(plan.rows[12].token_id == 300u && plan.spec_drafts[11] == 300u);
    CHECK(plan.rows[13].token_id == 301u && plan.spec_drafts[12] == 301u);
    CHECK(s0.pending_q_sparse.size() == 10u);
    std::printf("TEST_RESOLVE_RESIZE PASS\n");
}

void test_dinkelbach_stream_scaling() {
    CHECK(dspine2_stream_min_cum_prob(0.0, 1u) == 0.0);
    CHECK(dspine2_stream_min_cum_prob(0.0, 4u) == 0.0);
    CHECK(dspine2_stream_min_cum_prob(-0.5, 2u) == 0.0);
    CHECK(dspine2_stream_min_cum_prob(NAN, 2u) == 0.0);
    CHECK(dspine2_stream_min_cum_prob(1.5, 1u) == 1.0);
    CHECK(dspine2_stream_min_cum_prob(0.30, 1u) == 0.30);

    double prev = 0.0;
    for (uint32_t s = 1u; s <= 16u; ++s) {
        const double th = dspine2_stream_min_cum_prob(0.30, s);
        CHECK(th >= prev && th <= 1.0);
        prev = th;
    }

    auto sim_k = [](double th, double p1 = 0.68, double decay = 0.99) -> uint32_t {
        double cum = 1.0;
        uint32_t k = 0;
        for (uint32_t j = 1u; j <= 8u; ++j) {
            k = j;
            cum *= p1 * std::pow(decay, double(j - 1u));
            if (cum < th) break;
        }
        return k;
    };

    const std::array<uint32_t, 4> streams = {1u, 2u, 4u, 8u};
    const std::array<uint32_t, 4> expected_k = {4u, 3u, 2u, 2u};
    for (size_t i = 0; i < streams.size(); ++i) {
        const double th = dspine2_stream_min_cum_prob(0.30, streams[i]);
        const uint32_t k = sim_k(th);
        CHECK(k == expected_k[i]);
        std::printf("DINKELBACH s=%u th=%.6f k=%u M_total=%u\n",
                    streams[i], th, k, (k + 1u) * streams[i]);
    }
    std::printf("TEST_DINKELBACH PASS\n");
}

void test_merge_topk_multirank_determinism() {
    constexpr uint32_t k = 1024u;
    std::vector<uint32_t> base_ids(3u * k);
    std::vector<float> base_vals(3u * k);
    Rng rng(0xBADC0FFE11223344ULL);
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t i = 0; i < k; ++i) {
            base_ids[r * k + i] = r * 43104u + i;
            if (i >= 300u && i < 380u) base_vals[r * k + i] = 0.25f;
            else if (i >= 380u && i < 400u) base_vals[r * k + i] = ((i + r) & 1u) ? -0.0f : 0.0f;
            else base_vals[r * k + i] = float(rng.uniform01() * 10.0 - 5.0);
        }
    }
    base_ids[5] = UINT32_MAX; base_vals[5] = 999.f;
    base_ids[k + 7] = 43104u + 7u; base_vals[k + 7] = NAN;
    base_ids[2u * k + 9] = 86208u + 9u; base_vals[2u * k + 9] = INFINITY;

    std::vector<uint32_t> ref_ids(k), got_ids(k), got2_ids(k);
    std::vector<float> ref_vals(k), got_vals(k), got2_vals(k);
    dspine2_merge_topk(base_ids.data(), base_vals.data(), 1u, k, k, ref_ids.data(), ref_vals.data(), true);

    std::array<unsigned, 3> perm = {0u, 1u, 2u};
    std::vector<uint32_t> pids(3u * k);
    std::vector<float> pvals(3u * k);
    do {
        for (unsigned dst = 0; dst < 3u; ++dst) {
            const unsigned src = perm[dst];
            std::memcpy(pids.data() + dst * k, base_ids.data() + src * k, k * sizeof(uint32_t));
            std::memcpy(pvals.data() + dst * k, base_vals.data() + src * k, k * sizeof(float));
        }
        dspine2_merge_topk(pids.data(), pvals.data(), 1u, k, k, got_ids.data(), got_vals.data(), false);
        std::vector<std::pair<uint32_t, uint32_t>> ref_pairs(k), got_pairs(k);
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t rb = 0, gb = 0;
            std::memcpy(&rb, &ref_vals[i], 4);
            std::memcpy(&gb, &got_vals[i], 4);
            ref_pairs[i] = {ref_ids[i], rb};
            got_pairs[i] = {got_ids[i], gb};
        }
        std::sort(ref_pairs.begin(), ref_pairs.end());
        std::sort(got_pairs.begin(), got_pairs.end());
        CHECK(ref_pairs == got_pairs);
    } while (std::next_permutation(perm.begin(), perm.end()));

    dspine2_merge_topk(base_ids.data(), base_vals.data(), 1u, k, k, got_ids.data(), got_vals.data(), false);
    dspine2_merge_topk(base_ids.data(), base_vals.data(), 1u, k, k, got2_ids.data(), got2_vals.data(), false);
    CHECK(std::memcmp(got_ids.data(), got2_ids.data(), k * sizeof(uint32_t)) == 0);
    CHECK(std::memcmp(got_vals.data(), got2_vals.data(), k * sizeof(float)) == 0);

    std::vector<uint32_t> zids(3u * k);
    std::vector<float> zvals(3u * k);
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t i = 0; i < k; ++i) {
            zids[r * k + i] = r * 43104u + i;
            zvals[r * k + i] = ((i + r) & 1u) ? -0.0f : 0.0f;
        }
    }
    dspine2_merge_topk(zids.data(), zvals.data(), 1u, k, k, got_ids.data(), got_vals.data(), false);
    std::vector<uint8_t> seen(k, 0u);
    for (uint32_t i = 0; i < k; ++i) {
        CHECK(got_ids[i] < k && !seen[got_ids[i]]);
        seen[got_ids[i]] = 1u;
        uint32_t bits = 0, exp_bits = (got_ids[i] & 1u) ? 0x80000000u : 0x00000000u;
        std::memcpy(&bits, &got_vals[i], 4);
        CHECK(bits == exp_bits);
    }

    uint32_t h_ids[3 * 2] = {0x80000005u, 0x80000001u, 0x80000002u, 0x80000003u, 0x80000004u, UINT32_MAX};
    float h_vals[3 * 2] = {1.0f, 1.0f, 2.0f, 1.0f, 0.5f, 10.0f};
    uint32_t h_out_ids[2]{};
    float h_out_vals[2]{};
    dspine2_merge_topk(h_ids, h_vals, 1u, 2u, 2u, h_out_ids, h_out_vals, false);
    CHECK((h_out_ids[0] == 0x80000002u && h_out_ids[1] == 0x80000001u) ||
          (h_out_ids[0] == 0x80000001u && h_out_ids[1] == 0x80000002u));
    std::printf("TEST_MERGE_TOPK PASS\n");
}

void test_hybrid_agree_and_slab_layout() {
    struct HybridAgree {
        uint32_t status;
        uint8_t ext_lens[kDspine2Slots];
        uint64_t digest;
    };
    static_assert(sizeof(HybridAgree) <= kRdmaInlineMaxBytes);
    static_assert(kDspine2HostStageBytes == 3080192u);
    static_assert(kDspine2HostStageBytes % 4096u == 0u);
    static_assert(kDspine2PktBytes % 4096u == 0u);
    static_assert(kDspine2IdsBytes % 4096u == 0u);
    static_assert(kDspine2ValsBytes % 4096u == 0u);
    static_assert(kDspine2TailIdsBytes % 4096u == 0u);
    static_assert(kDspine2ScoresBytes % 4096u == 0u);

    auto check_agree = [](const std::array<HybridAgree, 3> &msgs) -> Status {
        uint32_t codes[3] = {msgs[0].status, msgs[1].status, msgs[2].status};
        std::sort(codes, codes + 3);
        for (uint32_t c : codes)
            if (c != HM_ENGINE_OK) return Status(c);
        for (int p = 1; p < 3; ++p) {
            if (std::memcmp(msgs[p].ext_lens, msgs[0].ext_lens, kDspine2Slots) != 0 ||
                msgs[p].digest != msgs[0].digest)
                return HM_ENGINE_E_PROTOCOL;
        }
        return HM_ENGINE_OK;
    };

    HybridAgree ok{};
    ok.status = HM_ENGINE_OK;
    ok.ext_lens[0] = 5u;
    ok.digest = 0x123456789ABCDEF0ULL;
    CHECK(check_agree({ok, ok, ok}) == HM_ENGINE_OK);

    HybridAgree diff_len = ok;
    diff_len.ext_lens[0] = 4u;
    CHECK(check_agree({ok, diff_len, ok}) == HM_ENGINE_E_PROTOCOL);

    HybridAgree diff_hash = ok;
    diff_hash.digest ^= 1ULL;
    CHECK(check_agree({ok, ok, diff_hash}) == HM_ENGINE_E_PROTOCOL);

    HybridAgree err_r2 = ok;
    err_r2.status = HM_ENGINE_E_CAPACITY;
    CHECK(check_agree({ok, ok, err_r2}) == HM_ENGINE_E_CAPACITY);

    std::printf("SLAB_BYTES=%zu\n", kDspine2HostStageBytes);
    std::printf("TEST_AGREE_AND_SLAB PASS\n");
}

void test_index_queries_balanced_chunking() {
    // Ground-truth sanity checks matching test_runtime.cpp:3639-3659.
    CHECK(select_scratch_bytes(32u, 1048576u, false) == 33554688u);
    CHECK(index_chunk_rows(1048576u, false, 1u) == 32u);
    CHECK(index_chunk_rows(1048576u, true, 1u) == 64u);
    CHECK(index_chunk_rows(409609u, false, 1u) == 81u);
    CHECK(index_chunk_rows(204805u, false, 2u) == 163u);
    CHECK(index_chunk_rows(409609u, true, 1u) == 163u);
    CHECK(index_chunk_rows(524297u, false, 1u) == 63u);
    CHECK(index_chunk_rows(262152u, false, 2u) == 127u);
    CHECK(index_chunk_rows(524297u, true, 1u) == 127u);

    auto collect_greedy = [](unsigned count, unsigned cap) {
        std::vector<unsigned> out;
        for (unsigned off = 0; off < count; off += cap)
            out.push_back(std::min(cap, count - off));
        return out;
    };
    auto collect_balanced = [](unsigned count, unsigned cap) {
        std::vector<unsigned> out;
        const unsigned step = index_chunk_step(count, cap);
        CHECK(step > 0u && step <= cap);
        for (unsigned off = 0; off < count; off += step)
            out.push_back(std::min(step, count - off));
        return out;
    };

    CHECK(index_chunk_step(0u, 63u) == 0u);
    CHECK(index_chunk_step(64u, 0u) == 0u);
    CHECK(collect_balanced(64u, 63u) == (std::vector<unsigned>{32u, 32u}));
    CHECK(collect_balanced(72u, 63u) == (std::vector<unsigned>{36u, 36u}));
    CHECK(collect_balanced(128u, 63u) == (std::vector<unsigned>{43u, 43u, 42u}));
    CHECK(collect_balanced(128u, 127u) == (std::vector<unsigned>{64u, 64u}));
    CHECK(collect_balanced(63u, 63u) == (std::vector<unsigned>{63u}));
    CHECK(collect_balanced(1u, 63u) == (std::vector<unsigned>{1u}));
    CHECK(collect_balanced(96u, 63u) == (std::vector<unsigned>{48u, 48u}));
    CHECK(collect_balanced(127u, 63u) == (std::vector<unsigned>{43u, 43u, 41u}));
    CHECK(collect_balanced(129u, 63u) == (std::vector<unsigned>{43u, 43u, 43u}));
    CHECK(collect_balanced(96u, 81u) == (std::vector<unsigned>{48u, 48u}));
    CHECK(collect_balanced(128u, 81u) == (std::vector<unsigned>{64u, 64u}));

    auto launch_sum = [](const std::vector<unsigned> &chunks, unsigned n) {
        unsigned total = 0u;
        for (unsigned m : chunks) total += select_scores_launches(m, n);
        return total;
    };

    // Exact launch-saving verification at 524,288.
    CHECK(launch_sum(collect_greedy(64u, 63u), 524297u) == 23u);
    CHECK(launch_sum(collect_balanced(64u, 63u), 524297u) == 2u);
    CHECK(launch_sum(collect_greedy(72u, 63u), 524297u) == 23u);
    CHECK(launch_sum(collect_balanced(72u, 63u), 524297u) == 2u);
    CHECK(launch_sum(collect_greedy(128u, 63u), 524297u) == 24u);
    CHECK(launch_sum(collect_balanced(128u, 63u), 524297u) == 3u);
    CHECK(launch_sum(collect_greedy(128u, 127u), 262152u) == 23u);
    CHECK(launch_sum(collect_balanced(128u, 127u), 262152u) == 2u);
    CHECK(3u * (launch_sum(collect_greedy(128u, 127u), 262152u) -
                launch_sum(collect_balanced(128u, 127u), 262152u)) == 63u);

    // Exhaustive invariant check across counts 1..576 and caps {32, 63, 81, 127, 163}.
    for (unsigned cap : {32u, 63u, 81u, 127u, 163u}) {
        for (unsigned count = 1u; count <= kSpecBatchRows; ++count) {
            const auto g = collect_greedy(count, cap);
            const auto b = collect_balanced(count, cap);
            CHECK(b.size() == g.size());
            const unsigned sum = std::accumulate(b.begin(), b.end(), 0u);
            CHECK(sum == count);
            for (unsigned m : b) CHECK(m >= 1u && m <= cap);
            CHECK(b.back() >= g.back());
        }
    }
    std::printf("CHUNK_SAVINGS 524K_L20_64=23->2 524K_L20_72=23->2 524K_L20_128=24->3 524K_cr2_128=69->6\n");
    std::printf("TEST_INDEX_CHUNKS PASS\n");
}

void test_decode_meta_off_and_rollback_aliasing() {
    static_assert(kArgHostBufBytes == 65536u);
    static_assert(kDecodeMetaOff == 8192u);
    static_assert(kDecodeMetaOff >= size_t(kSpecBatchRows) * 8u);
    static_assert(kDecodeMetaOff % alignof(uint32_t) == 0u);
    static_assert(kDecodeMetaOff + size_t(kSpecBatchRows) * 14u <= size_t(kMaxRows) * sizeof(uint32_t));
    static_assert(kDecodeMetaOff + size_t(kAttnBatchRows) * 14u == kArgHostBufBytes);
    static_assert(kDecodeMetaOff + size_t(kMaxRows) * 14u == 122880u);
    static_assert(kDecodeMetaOff + size_t(kMaxRows) * 14u > kArgHostBufBytes);

    // Non-overlap check for greedy readback [0, 4608), metadata [8192, 16256), h_in [32768, 49152).
    {
        std::array<uint32_t, kMaxRows * 2u> arg_buf{};
        auto *meta = reinterpret_cast<uint8_t *>(arg_buf.data()) + kDecodeMetaOff;
        auto *pos = reinterpret_cast<uint32_t *>(meta);
        auto *tok = pos + kSpecBatchRows;
        auto *erow = tok + kSpecBatchRows;
        auto *kind = reinterpret_cast<uint8_t *>(erow + kSpecBatchRows);
        auto *valid = kind + kSpecBatchRows;
        for (uint32_t r = 0; r < kSpecBatchRows; ++r) {
            pos[r] = 100u + r;
            tok[r] = (r % 1024u) + 1u;
            erow[r] = r;
            kind[r] = uint8_t(r % 3u);
            valid[r] = uint8_t(kind[r] == 0u ? 1u : 0u);
        }
        std::fill_n(arg_buf.data(), size_t(kSpecBatchRows) * 2u, 0x7f800000u);
        std::fill_n(arg_buf.data() + kMaxRows, size_t(kMaxRows), 0xdeadbeefu);
        for (uint32_t r = 0; r < kSpecBatchRows; ++r) {
            CHECK(pos[r] == 100u + r && tok[r] == (r % 1024u) + 1u && erow[r] == r);
            CHECK(kind[r] == uint8_t(r % 3u) && valid[r] == uint8_t(kind[r] == 0u ? 1u : 0u));
        }
    }

    // Rollback aliasing check across rows in {17, 18, 64, 2409}.
    std::vector<uint32_t> tok_map(kVocab, 0u);
    for (uint32_t id = 0; id < 2048u; ++id) tok_map[id] = 100u + id * 3u;
    for (uint32_t rows : {17u, 18u, 64u, 2409u}) {
        StepPlan plan{};
        plan.rows.resize(rows);
        for (uint32_t r = 0; r < rows; ++r) {
            plan.rows[r].token_id = (r % 1024u) + 1u;
            plan.rows[r].kind = (r % 7u == 0u) ? 1u : 0u;
        }
        std::array<uint32_t, kMaxRows * 2u> arg_buf{};
        auto *meta = reinterpret_cast<uint8_t *>(arg_buf.data()) + kDecodeMetaOff;
        auto *m_pos = reinterpret_cast<uint32_t *>(meta);
        auto *m_tok = m_pos + rows;
        auto *m_erow = m_tok + rows;
        auto *m_kind = reinterpret_cast<uint8_t *>(m_erow + rows);
        auto *m_valid = m_kind + rows;
        for (uint32_t r = 0; r < rows; ++r) {
            m_pos[r] = r;
            m_tok[r] = plan.rows[r].token_id;
            m_erow[r] = 0u;
            m_kind[r] = uint8_t(plan.rows[r].kind);
            m_valid[r] = uint8_t(plan.rows[r].kind == 0u ? 1u : 0u);
        }
        std::fill_n(arg_buf.data(), size_t(rows) * 2u, 0x7f800000u);
        std::fill_n(arg_buf.data() + kMaxRows, size_t(kMaxRows), 0xdeadbeefu);
        if (rows <= kSpecBatchRows) {
            for (uint32_t r = 0; r < rows; ++r) {
                CHECK(m_tok[r] == plan.rows[r].token_id);
                CHECK(m_valid[r] == uint8_t(plan.rows[r].kind == 0u ? 1u : 0u));
            }
        } else {
            // Confirm rows = 2409 does collide with readback [0, 19272) and h_in [32768, 65536).
            CHECK(size_t(rows) * 8u > kDecodeMetaOff);
            CHECK(kDecodeMetaOff + size_t(rows) * 14u > size_t(kMaxRows) * sizeof(uint32_t));
        }

        // Full-buffer poison verifies rollback reading plan.rows stays exact for all row counts.
        arg_buf.fill(0x7f800000u);
        const int64_t snap_hist[3] = {5, 6, 7};
        int64_t got_hist[3] = {0, 0, 0};
        int64_t want_hist[3] = {5, 6, 7};
        const uint32_t valid_rows = std::min<uint32_t>(rows - 1u, 15u);
        std::array<uint32_t, kMaxRows> rb_tok{};
        std::array<uint8_t, kMaxRows> rb_valid{};
        for (uint32_t r = 0; r < valid_rows; ++r) {
            rb_tok[r] = plan.rows[r].token_id;
            rb_valid[r] = plan.rows[r].kind == 0u ? 1u : 0u;
        }
        eng_hist_rollback(got_hist, snap_hist, rb_tok.data(), rb_valid.data(),
                          valid_rows, tok_map.data());
        for (uint32_t r = 0; r < valid_rows; ++r)
            eng_hist_step(want_hist, engram_comp_id(rb_tok[r], rb_valid[r] != 0u, tok_map.data()));
        for (int i = 0; i < 3; ++i) CHECK(got_hist[i] == want_hist[i]);
    }
    std::printf("ARG_HOST_BYTES=%zu META_OFF=%zu ATTN_END=%zu MAX_END=%zu\n",
                kArgHostBufBytes, kDecodeMetaOff,
                kDecodeMetaOff + size_t(kAttnBatchRows) * 14u,
                kDecodeMetaOff + size_t(kMaxRows) * 14u);
    std::printf("TEST_META_OFF_AND_ROLLBACK PASS\n");
}

void test_k_signal_seq_mirror_model() {
    // Models Candidate A v2 k_signal_seq unconditional mirror store.
    auto signal = [](uint64_t *flag, uint64_t seq, const uint32_t *dev_err, uint32_t *mirror) {
        if (dev_err && mirror) *mirror = *dev_err;
        *flag = seq;
    };
    uint64_t flag = 0u;
    uint32_t dev_err = 0u;
    uint32_t mirror = 99u; // stale non-zero value must be cleared when dev_err == 0
    signal(&flag, 1u, &dev_err, &mirror);
    CHECK(flag == 1u && mirror == 0u);

    dev_err = 7u;
    signal(&flag, 2u, &dev_err, &mirror);
    CHECK(flag == 2u && mirror == 7u);

    dev_err = 0u;
    mirror = 55u;
    signal(&flag, 3u, &dev_err, nullptr);
    CHECK(flag == 3u && mirror == 55u);
    std::printf("TEST_SIGNAL_MIRROR PASS\n");
}


struct Dspine2HybridBudget {
    uint32_t global_room = kSpecBatchRows;
    uint32_t hybrid_room = kDspine2HybridMaxRows;
    uint32_t slot_max_drafts[kDspine2Slots]{};
    bool has_slot_max_drafts = false;
};

struct Dspine2DraftBudget {
    uint32_t global_room = kSpecBatchRows;
    uint32_t hybrid_used = 0;
    uint32_t hybrid_reserved = 0;
    uint32_t active_streams = 0;
    uint32_t slot_max_drafts[256]{};
    bool has_slot_limits = false;
};

uint32_t v3_slot_max_allowed(uint32_t pos, uint32_t emitted, uint32_t live_max_tokens,
                             uint32_t granted) {
    const uint32_t ctx_rem = pos < kContextMax ? kContextMax - pos : 0u;
    const uint32_t out_rem =
        live_max_tokens == 0u ? kSpecMaxRows : (emitted < live_max_tokens ? live_max_tokens - emitted : 0u);
    const uint32_t slot_max_tokens =
        std::min({kSpecMaxRows, ctx_rem, out_rem, std::max<uint32_t>(granted + 1u, kDspine2HybridMaxRows)});
    return slot_max_tokens > 1u ? slot_max_tokens - 1u : 0u;
}

struct V3Slot {
    const TokenHistory *hist = nullptr;
    uint32_t anchor = 0;
    uint32_t count = 0;
    uint32_t pending_draft_count = 0;
    uint32_t pending_drafts[kDspine2HybridMaxDrafts]{};
    uint32_t processed = 100u;
    uint32_t emitted = 50u;
    uint32_t offer_max_tokens = 0u;
    uint32_t live_max_tokens = 0u;
    bool greedy = true;
    uint32_t sparse_q_size = 0u;
    uint32_t one_hot_ids[kDspine2HybridMaxDrafts]{};
    double one_hot_probs[kDspine2HybridMaxDrafts]{};
};

Status v3_hybrid_suffix_extend(std::vector<V3Slot *> &slots, uint32_t suffix_limit,
                               uint32_t suffix_min, const Dspine2HybridBudget *budget) {
    if (!suffix_limit) return HM_ENGINE_OK;
    if (slots.empty() || slots.size() > kDspine2Slots) return HM_ENGINE_E_INVALID;
    uint32_t cur_rows = 0u;
    for (const auto *s : slots) {
        if (!s->pending_draft_count || s->pending_draft_count > s->count || s->count > kDspine2Block)
            return HM_ENGINE_E_PROTOCOL;
        cur_rows += 1u + s->pending_draft_count;
    }
    const uint32_t local_room = cur_rows < kDspine2HybridMaxRows ? kDspine2HybridMaxRows - cur_rows : 0u;
    uint32_t shared_room = local_room;
    if (budget) shared_room = std::min({shared_room, budget->hybrid_room, budget->global_room});
    const bool greedy = slots[0]->greedy;
    const uint32_t min_match = greedy ? std::max<uint32_t>(4u, suffix_min)
                                      : std::max<uint32_t>(6u, suffix_min);
    uint32_t ext_lens[kDspine2Slots]{};
    uint32_t ext_toks[kDspine2Slots][kDspine2HybridMaxDrafts]{};
    for (size_t b = 0; b < slots.size(); ++b) {
        const auto &seq = *slots[b];
        const uint32_t k_ds = seq.pending_draft_count;
        uint32_t max_rem = seq.processed < kContextMax - 1u ? kContextMax - seq.processed - 1u : 0u;
        if (seq.offer_max_tokens) {
            if (seq.emitted >= seq.offer_max_tokens) max_rem = 0u;
            else max_rem = std::min(max_rem, seq.offer_max_tokens - seq.emitted - 1u);
        }
        const uint32_t seq_room = max_rem > k_ds ? max_rem - k_ds : 0u;
        const uint32_t caller_room =
            (budget && budget->has_slot_max_drafts)
                ? (budget->slot_max_drafts[b] > k_ds ? budget->slot_max_drafts[b] - k_ds : 0u)
                : seq_room;
        const uint32_t max_ext =
            std::min({suffix_limit, seq_room, caller_room, shared_room, kDspine2HybridMaxDrafts - k_ds});
        if (max_ext) {
            const uint32_t k_ext = ngram_draft_extended(*seq.hist, seq.anchor, seq.pending_drafts,
                                                        k_ds, ext_toks[b], max_ext, min_match);
            if (k_ext > max_ext) return HM_ENGINE_E_PROTOCOL;
            ext_lens[b] = k_ext;
            shared_room -= k_ext;
        }
    }
    for (size_t b = 0; b < slots.size(); ++b) {
        const uint32_t k_ext = ext_lens[b];
        if (!k_ext) continue;
        auto &seq = *slots[b];
        const uint32_t k_ds = seq.pending_draft_count;
        if (!greedy) {
            for (uint32_t m = 0; m < k_ext; ++m) {
                seq.one_hot_ids[k_ds + m] = ext_toks[b][m];
                seq.one_hot_probs[k_ds + m] = 1.0;
            }
            seq.sparse_q_size = k_ds + k_ext;
        }
        for (uint32_t m = 0; m < k_ext; ++m) seq.pending_drafts[k_ds + m] = ext_toks[b][m];
        seq.pending_draft_count = k_ds + k_ext;
    }
    return HM_ENGINE_OK;
}

Status v3_finish_hybrid_subgroup(std::vector<V3Slot *> &group, Dspine2DraftBudget &budget,
                                 uint32_t suffix_limit, uint32_t suffix_min,
                                 std::vector<uint32_t> &observed_active) {
    observed_active.push_back(budget.active_streams ? budget.active_streams : uint32_t(group.size()));
    uint32_t old_group_rows = 0u, cur_rows = 0u;
    Dspine2HybridBudget hb{};
    hb.has_slot_max_drafts = budget.has_slot_limits;
    for (size_t b = 0; b < group.size(); ++b) {
        auto &s = *group[b];
        old_group_rows += 1u + s.count;
        cur_rows += 1u + s.pending_draft_count;
        if (budget.has_slot_limits) hb.slot_max_drafts[b] = budget.slot_max_drafts[b];
    }
    if (budget.hybrid_reserved < old_group_rows) return HM_ENGINE_E_PROTOCOL;
    budget.hybrid_reserved -= old_group_rows;
    const uint32_t freed = old_group_rows - cur_rows;
    const uint32_t committed = budget.hybrid_used + cur_rows + budget.hybrid_reserved;
    hb.global_room = budget.global_room + freed;
    hb.hybrid_room = committed < kDspine2HybridMaxRows ? kDspine2HybridMaxRows - committed : 0u;
    Status st = v3_hybrid_suffix_extend(group, suffix_limit, suffix_min, &hb);
    if (st != HM_ENGINE_OK) return st;
    uint32_t new_group_rows = 0u;
    for (const auto *s : group) new_group_rows += 1u + s->pending_draft_count;
    if (new_group_rows > budget.global_room + old_group_rows) return HM_ENGINE_E_PROTOCOL;
    budget.global_room = (budget.global_room + old_group_rows) - new_group_rows;
    budget.hybrid_used += new_group_rows;
    return HM_ENGINE_OK;
}

void test_cand_b_v3_fixes() {
    TokenHistory h;
    for (uint32_t t = 10u; t <= 30u; ++t) h.append(t, true);
    for (uint32_t t = 100u; t < 112u; ++t) h.append(t, true);
    h.append(10u, true);
    auto init_slot = [&](V3Slot &s, uint32_t count, uint32_t k_ds, bool greedy,
                         uint32_t live_max, uint32_t offer_max) {
        s = {};
        s.hist = &h;
        s.anchor = 10u;
        s.count = count;
        s.pending_draft_count = k_ds;
        for (uint32_t j = 0; j < k_ds; ++j) s.pending_drafts[j] = 11u + j;
        s.processed = 100u;
        s.emitted = 50u;
        s.live_max_tokens = live_max;
        s.offer_max_tokens = offer_max;
        s.greedy = greedy;
        s.sparse_q_size = greedy ? 0u : k_ds;
    };

    // Fix #1a: 576-row mixed batch (512 prefill + 61 suffix + 3 deferred -> global_room = 0).
    {
        V3Slot s;
        init_slot(s, 2u, 2u, true, 0u, 0u);
        Dspine2DraftBudget b{};
        b.global_room = kSpecBatchRows - (512u + 61u + 3u);
        b.hybrid_reserved = 3u;
        b.active_streams = 2u;
        b.has_slot_limits = true;
        b.slot_max_drafts[0] = v3_slot_max_allowed(100u, 50u, 0u, 2u);
        std::vector<V3Slot *> grp = {&s};
        std::vector<uint32_t> obs;
        CHECK(b.global_room == 0u);
        CHECK(v3_finish_hybrid_subgroup(grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK(s.pending_draft_count == 2u);
        CHECK(512u + 61u + (1u + s.pending_draft_count) == kSpecBatchRows);
        CHECK(obs.size() == 1u && obs[0] == 2u);
    }

    // Fix #1b: 574-row mixed batch (512 prefill + 57 suffix + 5 deferred -> global_room = 2).
    {
        V3Slot s;
        init_slot(s, 4u, 4u, true, 0u, 0u);
        Dspine2DraftBudget b{};
        b.global_room = kSpecBatchRows - (512u + 57u + 5u);
        b.hybrid_reserved = 5u;
        b.active_streams = 2u;
        b.has_slot_limits = true;
        b.slot_max_drafts[0] = v3_slot_max_allowed(100u, 50u, 0u, 4u);
        std::vector<V3Slot *> grp = {&s};
        std::vector<uint32_t> obs;
        CHECK(v3_finish_hybrid_subgroup(grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK(s.pending_draft_count == 6u);
        CHECK(s.pending_drafts[4] == 15u && s.pending_drafts[5] == 16u);
        CHECK(512u + 57u + (1u + s.pending_draft_count) == kSpecBatchRows);
        CHECK(b.global_room == 0u);
    }

    // Fix #1c: 576-row mixed batch where DSpine2 shrinks k_ds 6 -> 4 frees 2 rows safely.
    {
        V3Slot s;
        init_slot(s, 6u, 4u, true, 0u, 0u);
        Dspine2DraftBudget b{};
        b.global_room = 0u;
        b.hybrid_reserved = 7u;
        b.active_streams = 2u;
        b.has_slot_limits = true;
        b.slot_max_drafts[0] = v3_slot_max_allowed(100u, 50u, 0u, 6u);
        std::vector<V3Slot *> grp = {&s};
        std::vector<uint32_t> obs;
        CHECK(v3_finish_hybrid_subgroup(grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK(s.pending_draft_count == 6u && b.global_room == 0u);
    }

    // Fix #2: Lowered live slot.sp.max_tokens overrides stale offer.sp.max_tokens = 0.
    {
        V3Slot s;
        init_slot(s, 4u, 4u, true, 55u, 0u); // emitted=50, live max=55 -> max_allowed=4
        Dspine2DraftBudget b{};
        b.global_room = 100u;
        b.hybrid_reserved = 5u;
        b.active_streams = 1u;
        b.has_slot_limits = true;
        const uint32_t max_allowed = v3_slot_max_allowed(100u, 50u, 55u, 4u);
        CHECK(max_allowed == 4u);
        b.slot_max_drafts[0] = max_allowed;
        std::vector<V3Slot *> grp = {&s};
        std::vector<uint32_t> obs;
        CHECK(v3_finish_hybrid_subgroup(grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK(s.pending_draft_count <= max_allowed && s.pending_draft_count == 4u);

        init_slot(s, 4u, 4u, true, 57u, 0u); // max_allowed = 6 -> extends by 2
        b = {};
        b.global_room = 100u;
        b.hybrid_reserved = 5u;
        b.has_slot_limits = true;
        b.slot_max_drafts[0] = v3_slot_max_allowed(100u, 50u, 57u, 4u);
        CHECK(v3_finish_hybrid_subgroup(grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK(s.pending_draft_count == 6u);
    }

    // Fix #4: Mixed greedy + sampled batch shares ONE 16-row hybrid_room & total active_streams = 2.
    {
        V3Slot sg, ss;
        init_slot(sg, 5u, 5u, true, 0u, 0u);
        init_slot(ss, 5u, 5u, false, 0u, 0u);
        Dspine2DraftBudget b{};
        b.global_room = kSpecBatchRows - 12u;
        b.hybrid_reserved = 12u;
        b.active_streams = 2u;
        b.has_slot_limits = true;
        b.slot_max_drafts[0] = v3_slot_max_allowed(100u, 50u, 0u, 5u);
        std::vector<V3Slot *> g_grp = {&sg}, s_grp = {&ss};
        std::vector<uint32_t> obs;
        CHECK(v3_finish_hybrid_subgroup(g_grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK(v3_finish_hybrid_subgroup(s_grp, b, 128u, 4u, obs) == HM_ENGINE_OK);
        CHECK((1u + sg.pending_draft_count) + (1u + ss.pending_draft_count) == kDspine2HybridMaxRows);
        CHECK(sg.pending_draft_count == 9u && ss.pending_draft_count == 5u);
        CHECK(ss.sparse_q_size == ss.pending_draft_count);
        CHECK(obs.size() == 2u && obs[0] == 2u && obs[1] == 2u);
        CHECK(dspine2_stream_min_cum_prob(0.30, obs[0]) > dspine2_stream_min_cum_prob(0.30, 1u));
        CHECK(dspine2_stream_min_cum_prob(0.30, obs[1]) == dspine2_stream_min_cum_prob(0.30, 2u));
    }

    // Fix #3: use_cyclic_spec_verify ceiling raised 12 -> 18 & local_dec[6] == 48 B <= 96 B.
    {
        struct RowDec { uint32_t tok, flags; };
        static_assert(sizeof(RowDec) == 8u);
        static_assert(6u * sizeof(RowDec) == 48u && 6u * sizeof(RowDec) <= kRdmaInlineMaxBytes);
        static_assert(3u * 6u == 18u && kDspine2HybridMaxRows <= 18u);
        auto use_cyclic = [](uint32_t g) { return g >= 1u && g <= 18u; };
        CHECK(!use_cyclic(0u));
        for (uint32_t g = 1u; g <= 18u; ++g) CHECK(use_cyclic(g));
        CHECK(!use_cyclic(19u));
        for (uint32_t g : {13u, 14u, 15u, 16u, 17u, 18u}) {
            const uint32_t max_owned = (g + 2u) / 3u;
            CHECK(max_owned <= 6u && max_owned * sizeof(RowDec) <= kRdmaInlineMaxBytes);
            for (uint32_t r0 = 0u; r0 < 3u; ++r0) {
                uint32_t seen[18]{};
                for (uint32_t me = 0u; me < 3u; ++me) {
                    const uint32_t first_j = (me + 3u - (r0 % 3u)) % 3u;
                    RowDec local_dec[6]{};
                    for (uint32_t j = first_j; j < g; j += 3u) {
                        const uint32_t idx = j / 3u;
                        CHECK((r0 + j) % 3u == me);
                        CHECK(idx < max_owned && idx < 6u);
                        local_dec[idx] = {1000u + j, 1u};
                        seen[j]++;
                    }
                    (void)local_dec;
                }
                for (uint32_t j = 0u; j < g; ++j) CHECK(seen[j] == 1u);
            }
        }
    }
    std::printf("TEST_CAND_B_V3_FIXES PASS\n");
}

} // namespace

int main() {
    test_sampled_and_greedy_tv0();
    test_rollback_all_splits();
    test_hybrid_suffix_and_tenant_isolation();
    test_resolve_drafts_grow_and_shrink();
    test_dinkelbach_stream_scaling();
    test_merge_topk_multirank_determinism();
    test_hybrid_agree_and_slab_layout();
    test_index_queries_balanced_chunking();
    test_decode_meta_off_and_rollback_aliasing();
    test_k_signal_seq_mirror_model();
    test_cand_b_v3_fixes();
    std::printf("SUMMARY checks=%d fails=%d\n", g_t.checks, g_t.fails);
    return g_t.fails == 0 ? 0 : 1;
}
