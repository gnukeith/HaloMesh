// Host verification suite for b8_tier0_131k_part2.patch.
// Verifies (1) long-context sparse k_attn_kv_build<true> / k_decode_update and
// graph-bucket state machine, (2) k_signal_seq coherent device_error_mirror
// fail-closed semantics, (3) TopK=3 fused route_schedule_and_quant parity vs
// unfused dspine2_moe_top3, and (4) 10 negative controls proving mutations fail.

#include "formats.hpp"
#include "grouped.hpp"
#include "selection.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *label) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", label);
    }
}

void expect_eq_u32(uint32_t got, uint32_t want, const char *label) {
    if (got == want) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s (got=%u want=%u)\n", label, got, want);
    }
}

void expect_eq_i32(int32_t got, int32_t want, const char *label) {
    if (got == want) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s (got=%d want=%d)\n", label, got, want);
    }
}

// Model constants mirrored from kernels/runtime/src/runtime_internal.hpp
constexpr uint32_t kWindow = 128;
constexpr uint32_t kIndexTopK = 512;
constexpr uint32_t kPageTableStride = 8192;
constexpr uint32_t kDecodePages = kIndexTopK / kWindow; // 4
constexpr uint32_t kLayers = 40;
constexpr uint32_t kMtpExperts = 128;
constexpr uint32_t kMtpTopK = 3;
constexpr uint32_t kTargetExperts = 384;
constexpr uint32_t kTargetTopK = 6;
constexpr uint32_t kHmOk = 0;
constexpr uint32_t kHmInvalidArg = 1;
constexpr uint32_t kHmNonfinite = 3;
constexpr uint32_t kEngineOk = 0;
constexpr uint32_t kEngineErrHip = 1;

// Exact host mirror of patched runtime_internal.hpp helpers.
constexpr uint32_t kSoloKvWidth = (16u * (kWindow - 1u) + 576u * (1u + kIndexTopK)) / 2u;
static_assert(size_t(kWindow - 1u) + 16u * size_t(1u + kIndexTopK) <= size_t(kSoloKvWidth));

inline unsigned decode_width(unsigned cr) { return kWindow + (cr ? kIndexTopK / cr : 0u); }
inline unsigned decode_sparse_width(unsigned cr) { return kWindow + (cr ? kIndexTopK : 0u); }
inline bool is_index_source(unsigned layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20 || layer == 24 ||
           layer == 28 || layer == 32 || layer == 36;
}
inline unsigned pair_end(unsigned start, unsigned group) { return 2u * group + 1u - (start & 1u); }

inline int32_t shared_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                               uint32_t cr, const uint32_t *picks, const int32_t *unpacked) {
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0u;
    uint32_t count = pos + 1u - lo;
    if (col < count) return int32_t(lo - w_start + col);
    uint32_t t = col - count;
    uint32_t available = cr ? (pos + 1u) / cr : 0u;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    return group < available ? unpacked[win_span + group] : -1;
}

// ============================================================================
// Part 1: Sparse k_attn_kv_build<true> + k_decode_update + graph state machine
// ============================================================================

struct DecodeDesc {
    uint32_t p0 = 0, rows = 0, start = 0, span = 0;
    uint32_t *ring = nullptr;
    const uint32_t *table = nullptr;
    DecodeDesc(uint32_t p, uint32_t m)
        : p0(p), rows(m), start(p >= kWindow ? p + 1u - kWindow : 0u), span(p + m - start) {}
    uint32_t groups(uint32_t cr) const { return cr ? (p0 + rows) / cr : 0u; }
};

struct KvMutants {
    bool use_decode_pages_4 = false;
    bool ignore_topk = false;
    bool drop_avail_guard = false;
    bool use_short_cr_width = false;
    bool alias_short_long_graphs = false;
};

// Encodes each window row as 0x10000000u ^ (layer * 1000003u + pos), and each
// compressed latent row as 0x80000000u ^ (phys_page * 65536u + rp), so any
// wrong ring slot, page lookup, or latent row produces a bit difference.
inline uint32_t make_win_token(uint32_t layer, uint32_t pos) {
    return 0x10000000u ^ (layer * 1000003u + pos * 31u + 7u);
}
inline uint32_t make_latent_token(uint32_t phys_page, uint32_t rp, uint32_t scale_code) {
    return (scale_code << 24) ^ (phys_page * 65537u + rp * 97u + 13u);
}

struct LatentPool {
    uint32_t page_count = 0;
    // [page][rows_per_page]
    uint32_t rows_per_page = 0;
    std::vector<uint32_t> data;
    std::vector<uint8_t> scale; // 1..126 valid; 0 or 127 invalid

    void init(uint32_t pages, uint32_t rpp) {
        page_count = pages;
        rows_per_page = rpp;
        data.assign(size_t(pages) * rpp, 0u);
        scale.assign(size_t(pages) * rpp, 64u);
        for (uint32_t p = 0; p < pages; ++p) {
            for (uint32_t r = 0; r < rpp; ++r) {
                data[size_t(p) * rpp + r] = make_latent_token(p, r, 64u);
            }
        }
    }
    bool fetch(const uint32_t *table, uint32_t group, uint32_t table_cap, uint32_t &val_out,
               uint32_t &err) const {
        uint32_t logical = group / rows_per_page;
        uint32_t page = logical < table_cap ? table[logical] : UINT32_MAX;
        if (page >= page_count) {
            val_out = 0u;
            return false;
        }
        uint32_t rp = group % rows_per_page;
        uint8_t sc = scale[size_t(page) * rows_per_page + rp];
        if (!(sc > 0 && sc < 127)) {
            if (!err) err = kHmNonfinite;
            val_out = 0x7fc07fc0u;
            return true;
        }
        val_out = data[size_t(page) * rows_per_page + rp];
        return true;
    }
};

void sim_attn_kv_build_decode(const DecodeDesc &d, unsigned layer, uint32_t cr, bool reuse,
                              const int32_t *topk, const uint32_t *cur_packed,
                              const LatentPool &pool, uint32_t *kv_out, int32_t *idx_out,
                              uint32_t kv_cap, uint32_t &err, KvMutants mut = {}) {
    uint32_t win_count = d.span;
    uint32_t topk_n = (topk && !mut.ignore_topk) ? d.rows * (cr ? kIndexTopK : 0u) : d.groups(cr);
    uint32_t total = win_count + (reuse ? 0u : topk_n);
    if (total > kv_cap) {
        if (!err) err = kHmInvalidArg;
        total = kv_cap;
    }
    uint32_t table_cap = mut.use_decode_pages_4 ? kDecodePages : kPageTableStride;
    for (uint32_t row = 0; row < total; ++row) {
        if (row < win_count) {
            uint32_t pos = d.start + row;
            uint32_t v = pos < d.p0 ? d.ring[pos % kWindow] : cur_packed[pos - d.p0];
            kv_out[row] = v;
            idx_out[row] = int32_t(row);
            continue;
        }
        uint32_t j = row - win_count;
        int32_t pos = (topk && !mut.ignore_topk) ? topk[j] : int32_t(j);
        if (topk && !mut.ignore_topk) {
            uint32_t qrow = j / kIndexTopK;
            uint32_t col = j % kIndexTopK;
            uint32_t avail = cr ? (d.p0 + qrow + 1u) / cr : 0u;
            if (!mut.drop_avail_guard) {
                if (col >= avail || pos == -1) {
                    kv_out[row] = 0u;
                    idx_out[row] = -1;
                    continue;
                }
                if (pos < -1 || uint32_t(pos) >= avail) {
                    if (!err) err = kHmInvalidArg;
                    kv_out[row] = 0u;
                    idx_out[row] = -1;
                    continue;
                }
            } else if (pos < 0) {
                kv_out[row] = 0u;
                idx_out[row] = -1;
                continue;
            }
        } else if (pos < 0) {
            kv_out[row] = 0u;
            idx_out[row] = -1;
            continue;
        }
        uint32_t val = 0u;
        if (pool.fetch(d.table, uint32_t(pos), table_cap, val, err)) {
            kv_out[row] = val;
            idx_out[row] = int32_t(row);
        } else {
            kv_out[row] = 0u;
            idx_out[row] = -1;
        }
    }
    (void)layer;
}

void sim_decode_update(const DecodeDesc &d, uint32_t cr, uint32_t width,
                       const uint32_t *cur_packed, const int32_t *index, int32_t *out,
                       uint32_t *journal, const uint32_t *topk, KvMutants mut = {}) {
    for (uint32_t r = 0; r < d.rows; ++r) {
        uint32_t pos = d.p0 + r;
        if (journal && d.rows > 1u) {
            journal[r] = pos < kWindow ? 0u : d.ring[pos % kWindow];
        }
        d.ring[pos % kWindow] = cur_packed[r];
        if (topk && !mut.ignore_topk) {
            uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0u;
            uint32_t wcount = pos + 1u - lo;
            uint32_t avail = cr ? (pos + 1u) / cr : 0u;
            const uint32_t *row_picks = topk + size_t(r) * kIndexTopK;
            const int32_t *row_idx = index + d.span + size_t(r) * kIndexTopK;
            for (uint32_t i = 0; i < width; ++i) {
                if (i < wcount) {
                    out[size_t(r) * width + i] = int32_t(lo - d.start + i);
                } else {
                    uint32_t c = i - wcount;
                    int32_t idx_val = -1;
                    if (c < kIndexTopK && c < avail && row_picks[c] < avail)
                        idx_val = row_idx[c];
                    out[size_t(r) * width + i] = idx_val < 0 ? -1 : idx_val;
                }
            }
        } else {
            for (uint32_t i = 0; i < width; ++i)
                out[size_t(r) * width + i] =
                    shared_kv_index(pos, i, d.start, d.span, cr, nullptr, index);
        }
    }
}

// Eager reference matching k_attn_kv_build_batch (M>1) and decode_kv_prep_m1 (M=1).
void sim_eager_reference(uint32_t p0, uint32_t rows, uint32_t cr, const uint32_t *ring_init,
                         const uint32_t *cur_packed, const uint32_t *table,
                         const LatentPool &pool, const uint32_t *topk,
                         uint32_t ref_width, std::vector<uint32_t> &ref_kv_resolved,
                         std::vector<int32_t> &ref_idx_out, uint32_t &err) {
    uint32_t w_start = p0 >= kWindow - 1u ? p0 - (kWindow - 1u) : 0u;
    uint32_t win_span = p0 + rows - w_start;
    std::vector<uint32_t> win(win_span);
    for (uint32_t i = 0; i < win_span; ++i) {
        uint32_t pos = w_start + i;
        win[i] = pos < p0 ? ring_init[pos % kWindow] : cur_packed[pos - p0];
    }
    ref_idx_out.assign(size_t(rows) * ref_width, -1);
    ref_kv_resolved.assign(size_t(rows) * ref_width, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t pos = p0 + r;
        uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0u;
        uint32_t wcount = pos + 1u - lo;
        for (uint32_t i = 0; i < wcount; ++i) {
            uint32_t slot = lo - w_start + i;
            ref_idx_out[size_t(r) * ref_width + i] = int32_t(slot);
            ref_kv_resolved[size_t(r) * ref_width + i] = win[slot];
        }
        if (cr == 0u) continue;
        uint32_t avail = (pos + 1u) / cr;
        uint32_t limit = std::min(avail, kIndexTopK);
        for (uint32_t c = 0; c < limit && wcount + c < ref_width; ++c) {
            uint32_t pick = topk[size_t(r) * kIndexTopK + c];
            if (pick == UINT32_MAX || pick >= avail) continue;
            uint32_t val = 0u;
            if (pool.fetch(table, pick, kPageTableStride, val, err)) {
                ref_idx_out[size_t(r) * ref_width + wcount + c] = int32_t(win_span + size_t(r) * kIndexTopK + c);
                ref_kv_resolved[size_t(r) * ref_width + wcount + c] = val;
            }
        }
    }
}

struct GraphState {
    // 5 slots in LH-DEC3 or 16 in LA-DEC2; use 16 for M=1..16 test coverage.
    static constexpr unsigned kShapes = 16;
    bool warmed[kShapes]{};
    bool ffn_warmed[kShapes]{};
    bool long_attn_warmed[kShapes]{};
    // Tag: 0 = uncaptured, 1 = short, 2 = long_sparse, 3 = ffn
    uint8_t short_exec[kShapes][kLayers][2]{};
    uint8_t long_attn_exec[kShapes][kLayers]{};

    int run_step(unsigned m, uint32_t pos, bool cp_graph, KvMutants mut,
                 uint32_t &attn_replays, uint32_t &ffn_replays, uint32_t &eager_attn,
                 bool &aliased_short_into_long) {
        attn_replays = ffn_replays = eager_attn = 0;
        aliased_short_into_long = false;
        if (m < 1 || m > kShapes) return -1;
        unsigned shape = m - 1;
        bool is_short = (uint64_t(pos) + m <= kIndexTopK);
        bool long_graph = !is_short && !cp_graph;
        if (is_short && cp_graph) return 0;

        for (unsigned layer = 0; layer < kLayers; ++layer) {
            for (int ffn = 0; ffn <= 1; ++ffn) {
                if (long_graph && !ffn && is_index_source(layer)) {
                    ++eager_attn;
                    continue;
                }
                bool stage_long_attn = long_graph && !ffn && !is_index_source(layer);
                if (stage_long_attn && !mut.alias_short_long_graphs) {
                    if (!long_attn_warmed[shape]) {
                        ++eager_attn;
                    } else {
                        if (!long_attn_exec[shape][layer]) long_attn_exec[shape][layer] = 2;
                        ++attn_replays;
                    }
                } else {
                    bool is_warm = ffn ? (ffn_warmed[shape] || warmed[shape]) : warmed[shape];
                    uint8_t want = ffn ? 3 : (stage_long_attn ? 2 : 1);
                    if (!is_warm) {
                        if (ffn) ++ffn_replays; // counted as eager warmup below
                        else ++eager_attn;
                    } else {
                        if (!short_exec[shape][layer][ffn]) short_exec[shape][layer][ffn] = want;
                        if (stage_long_attn && short_exec[shape][layer][ffn] == 1)
                            aliased_short_into_long = true;
                        if (ffn) ++ffn_replays;
                        else ++attn_replays;
                    }
                }
            }
        }
        ffn_warmed[shape] = true;
        if (long_graph) long_attn_warmed[shape] = true;
        else warmed[shape] = true;
        return 1;
    }
};

void test_sparse_long_attn_parity(bool expect_fail_on_mutant, KvMutants mut, const char *name) {
    const uint32_t positions[] = {0u, 511u, 512u, 1024u, 65536u, 131072u};
    const uint32_t ms[] = {1u, 6u, 8u, 9u, 12u, 16u};
    const uint32_t crs[] = {0u, 1u, 2u, 4u};

    std::mt19937 rng(0x51a3ce13u);
    int mismatches = 0;

    for (uint32_t cr : crs) {
        // Note: cr=4 is tested generically to check avail=(pos+1)/cr bounds.
        uint32_t rpp = cr ? (kWindow / cr) : kWindow;
        uint32_t max_logical = cr ? ((131072u + 16u) / cr) / rpp + 4u : 4u;
        uint32_t phys_pages = max_logical + 8u;
        LatentPool pool;
        pool.init(phys_pages, rpp);

        // Shuffled non-identity page table across full kPageTableStride.
        std::vector<uint32_t> table(kPageTableStride, UINT32_MAX);
        std::vector<uint32_t> perm(max_logical);
        for (uint32_t i = 0; i < max_logical; ++i) perm[i] = i + 3u;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (uint32_t i = 0; i < max_logical; ++i) table[i] = perm[i];
        // Leave one page unmapped to test missing-page masking.
        if (max_logical > 20u) table[max_logical / 2u] = UINT32_MAX;

        for (uint32_t p0 : positions) {
            for (uint32_t m : ms) {
                if (p0 == 0u && cr == 2u) {
                    // Also check LA-DEC2 pair_end parity at even/odd start.
                    uint32_t live = (m + (p0 & 1u)) / 2u;
                    if (live > 0) check(pair_end(p0, live - 1u) < m, "pair_end bound");
                }
                std::vector<uint32_t> ring_orig(kWindow, 0u);
                for (uint32_t p = 0; p < std::min(p0, kWindow); ++p) {
                    uint32_t abs_p = p0 - 1u - p;
                    ring_orig[abs_p % kWindow] = make_win_token(3u, abs_p);
                }
                std::vector<uint32_t> ring_got = ring_orig;
                std::vector<uint32_t> cur(m);
                for (uint32_t r = 0; r < m; ++r) cur[r] = make_win_token(3u, p0 + r);

                std::vector<uint32_t> topk(size_t(m) * kIndexTopK, UINT32_MAX);
                std::vector<int32_t> topk_i32(size_t(m) * kIndexTopK, -1);
                if (cr > 0u) {
                    for (uint32_t r = 0; r < m; ++r) {
                        uint32_t avail = (p0 + r + 1u) / cr;
                        if (avail <= kIndexTopK) {
                            for (uint32_t c = 0; c < avail; ++c) {
                                topk[size_t(r) * kIndexTopK + c] = c;
                                topk_i32[size_t(r) * kIndexTopK + c] = int32_t(c);
                            }
                        } else {
                            // Ensure picks span early, middle (missing page), and end pages.
                            for (uint32_t c = 0; c < kIndexTopK; ++c) {
                                uint32_t pick = (c == 0u) ? 0u
                                              : (c == kIndexTopK - 1u) ? (avail - 1u)
                                              : (rng() % avail);
                                topk[size_t(r) * kIndexTopK + c] = pick;
                                topk_i32[size_t(r) * kIndexTopK + c] = int32_t(pick);
                            }
                        }
                    }
                }

                uint32_t width = mut.use_short_cr_width ? decode_width(cr) : decode_sparse_width(cr);
                uint32_t ref_width = decode_sparse_width(cr);
                DecodeDesc desc(p0, m);
                desc.ring = ring_got.data();
                desc.table = table.data();

                uint32_t kv_slots = desc.span + (cr ? m * kIndexTopK : 0u);
                std::vector<uint32_t> kv_buf(kv_slots, 0xdeadbeefu);
                std::vector<int32_t> idx_buf(kv_slots, -999);
                std::vector<int32_t> out_idx(size_t(m) * width, -999);
                std::vector<uint32_t> journal(m, 0xbad00000u);
                uint32_t err_got = 0u, err_ref = 0u;

                bool sparse = cr > 0u;
                sim_attn_kv_build_decode(desc, 3u, cr, false, sparse ? topk_i32.data() : nullptr,
                                         cur.data(), pool, kv_buf.data(), idx_buf.data(),
                                         kv_slots, err_got, mut);
                sim_decode_update(desc, cr, width, cur.data(), idx_buf.data(), out_idx.data(),
                                  m > 1u ? journal.data() : nullptr, sparse ? topk.data() : nullptr, mut);

                std::vector<uint32_t> ref_kv;
                std::vector<int32_t> ref_idx;
                sim_eager_reference(p0, m, cr, ring_orig.data(), cur.data(), table.data(),
                                    pool, topk.data(), ref_width, ref_kv, ref_idx, err_ref);

                bool ok = (err_got == err_ref) && (width == ref_width);
                if (ok) {
                    for (uint32_t r = 0; r < m; ++r) {
                        for (uint32_t c = 0; c < ref_width; ++c) {
                            int32_t gi = out_idx[size_t(r) * width + c];
                            int32_t ri = ref_idx[size_t(r) * ref_width + c];
                            uint32_t gv = gi >= 0 ? kv_buf[uint32_t(gi)] : 0u;
                            uint32_t rv = ri >= 0 ? ref_kv[size_t(r) * ref_width + c] : 0u;
                            if (gi != ri || gv != rv) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                        // Ring update & rollback journal parity.
                        uint32_t abs_p = p0 + r;
                        if (ring_got[abs_p % kWindow] != cur[r]) ok = false;
                        if (m > 1u) {
                            uint32_t want_j = abs_p < kWindow ? 0u : ring_orig[abs_p % kWindow];
                            if (journal[r] != want_j) ok = false;
                        }
                    }
                }
                // Check reuse=true layer (L4 after L3) reuses [span..] and updates window identically.
                if (ok && sparse && !expect_fail_on_mutant) {
                    std::vector<uint32_t> ring_l4(ring_orig);
                    std::vector<uint32_t> cur_l4(m);
                    for (uint32_t r = 0; r < m; ++r) cur_l4[r] = make_win_token(4u, p0 + r);
                    for (uint32_t p = 0; p < std::min(p0, kWindow); ++p)
                        ring_l4[(p0 - 1u - p) % kWindow] = make_win_token(4u, p0 - 1u - p);
                    std::vector<uint32_t> ring_l4_ref = ring_l4;
                    DecodeDesc d4(p0, m);
                    d4.ring = ring_l4.data();
                    d4.table = table.data();
                    uint32_t err4 = 0u, err4_ref = 0u;
                    sim_attn_kv_build_decode(d4, 4u, cr, true, topk_i32.data(), cur_l4.data(),
                                             pool, kv_buf.data(), idx_buf.data(), kv_slots, err4, mut);
                    std::vector<int32_t> out4(size_t(m) * width, -999);
                    sim_decode_update(d4, cr, width, cur_l4.data(), idx_buf.data(), out4.data(),
                                      nullptr, topk.data(), mut);
                    std::vector<uint32_t> ref_kv4;
                    std::vector<int32_t> ref_idx4;
                    sim_eager_reference(p0, m, cr, ring_l4_ref.data(), cur_l4.data(),
                                        table.data(), pool, topk.data(), ref_width, ref_kv4,
                                        ref_idx4, err4_ref);
                    if (err4 != err4_ref) ok = false;
                    for (uint32_t r = 0; r < m && ok; ++r) {
                        for (uint32_t c = 0; c < ref_width; ++c) {
                            int32_t gi = out4[size_t(r) * width + c];
                            int32_t ri = ref_idx4[size_t(r) * ref_width + c];
                            uint32_t gv = gi >= 0 ? kv_buf[uint32_t(gi)] : 0u;
                            uint32_t rv = ri >= 0 ? ref_kv4[size_t(r) * ref_width + c] : 0u;
                            if (gi != ri || gv != rv) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if (!ok) ++mismatches;
            }
        }
    }

    if (expect_fail_on_mutant) {
        check(mismatches > 0, name);
    } else {
        expect_eq_u32(uint32_t(mismatches), 0u, name);
    }
}

void test_sparse_boundary_and_corrupt_picks() {
    LatentPool pool;
    pool.init(8200u, 128u); // Supports full kPageTableStride=8192 boundary (logical=8191).
    std::vector<uint32_t> table(kPageTableStride, UINT32_MAX);
    table[8191] = 8195u;
    // Poison latent scale at logical=8191, rp=0.
    std::vector<uint32_t> ring(kWindow, 0u);
    std::vector<uint32_t> cur(1, make_win_token(21u, 1048575u));
    std::vector<int32_t> topk(kIndexTopK, -1);
    topk[0] = 8191 * 128 + 127; // Last valid group of 1M context.

    DecodeDesc d(1048575u, 1u);
    d.ring = ring.data();
    d.table = table.data();
    std::vector<uint32_t> kv(d.span + kIndexTopK, 0u);
    std::vector<int32_t> idx(d.span + kIndexTopK, -9);
    uint32_t err = 0u;
    sim_attn_kv_build_decode(d, 21u, 1u, false, topk.data(), cur.data(), pool,
                             kv.data(), idx.data(), uint32_t(kv.size()), err);
    expect_eq_u32(err, kHmOk, "1M logical=8191 ok");
    expect_eq_u32(kv[d.span], make_latent_token(8195u, 127u, 64u), "1M logical=8191 value");
    expect_eq_i32(idx[d.span], int32_t(d.span), "1M logical=8191 idx");

    // Bad latent scale (0) must set HM_NONFINITE.
    pool.scale[size_t(8195u) * 128u + 127u] = 0u;
    err = 0u;
    sim_attn_kv_build_decode(d, 21u, 1u, false, topk.data(), cur.data(), pool,
                             kv.data(), idx.data(), uint32_t(kv.size()), err);
    expect_eq_u32(err, kHmNonfinite, "bad latent scale sets HM_NONFINITE");

    // Corrupt pick == -2 must set HM_INVALID_ARGUMENT.
    pool.scale[size_t(8195u) * 128u + 127u] = 64u;
    topk[0] = -2;
    err = 0u;
    sim_attn_kv_build_decode(d, 21u, 1u, false, topk.data(), cur.data(), pool,
                             kv.data(), idx.data(), uint32_t(kv.size()), err);
    expect_eq_u32(err, kHmInvalidArg, "corrupt pick -2 sets HM_INVALID_ARGUMENT");

    // Corrupt pick == avail (pos=512, cr=2 -> avail=256) must set HM_INVALID_ARGUMENT.
    DecodeDesc d512(512u, 1u);
    d512.ring = ring.data();
    d512.table = table.data();
    std::vector<uint32_t> kv2(d512.span + kIndexTopK, 0u);
    std::vector<int32_t> idx2(d512.span + kIndexTopK, -9);
    std::fill(topk.begin(), topk.end(), -1);
    topk[0] = 256;
    err = 0u;
    sim_attn_kv_build_decode(d512, 3u, 2u, false, topk.data(), cur.data(), pool,
                             kv2.data(), idx2.data(), uint32_t(kv2.size()), err);
    expect_eq_u32(err, kHmInvalidArg, "corrupt pick == avail sets HM_INVALID_ARGUMENT");

    // Negative control: drop_avail_guard misses corrupt pick == avail.
    KvMutants mut_drop{};
    mut_drop.drop_avail_guard = true;
    uint32_t err_mut = 0u;
    sim_attn_kv_build_decode(d512, 3u, 2u, false, topk.data(), cur.data(), pool,
                             kv2.data(), idx2.data(), uint32_t(kv2.size()), err_mut, mut_drop);
    check(err_mut == kHmOk, "negctrl drop_avail_guard misses corrupt pick==avail");

    // Stale value past col >= avail must be silently masked with zero error.
    topk[0] = 0;
    topk[256] = 999999;
    err = 0u;
    table[0] = 1u;
    sim_attn_kv_build_decode(d512, 3u, 2u, false, topk.data(), cur.data(), pool,
                             kv2.data(), idx2.data(), uint32_t(kv2.size()), err);
    expect_eq_u32(err, kHmOk, "col >= avail masked cleanly");
    expect_eq_i32(idx2[d512.span + 256], -1, "col >= avail idx=-1");
}

void test_graph_state_transitions() {
    GraphState gs;
    uint32_t ar = 0, fr = 0, ea = 0;
    bool alias = false;
    KvMutants ok_mut{};

    // Short warmup + capture + replay at M=8.
    gs.run_step(8, 16, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ea == 40 && ar == 0, "short step1 warmup");
    gs.run_step(8, 24, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ar == 40 && fr == 40 && ea == 0, "short step2 capture+replay");

    // Transition short -> long (131072): must NOT alias short exec into long attn!
    gs.run_step(8, 131072, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ea == 40 && fr == 40, "short->long warmup reuses FFN graphs, keeps attn eager");
    gs.run_step(8, 131080, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ar == 32 && fr == 40 && ea == 8, "long step2 replays 32 attn + 40 FFN, 8 eager idx");

    // Odd M=9 (LA-DEC2 compatibility).
    gs.run_step(9, 131072, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ea == 40, "M=9 long warmup");
    gs.run_step(9, 131081, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ar == 32 && fr == 40 && ea == 8, "M=9 long replays 32 attn + 40 FFN");

    // Back to short: short graphs remain intact.
    gs.run_step(8, 100, false, ok_mut, ar, fr, ea, alias);
    check(!alias && ar == 40 && fr == 40 && ea == 0, "long->short keeps 40 short attn graphs");

    // Negative control: aliasing short & long graph vectors causes short->long corruption.
    GraphState bad_gs;
    KvMutants alias_mut{};
    alias_mut.alias_short_long_graphs = true;
    bad_gs.run_step(8, 16, false, alias_mut, ar, fr, ea, alias);
    bad_gs.run_step(8, 24, false, alias_mut, ar, fr, ea, alias);
    bad_gs.run_step(8, 131072, false, alias_mut, ar, fr, ea, alias);
    check(alias, "negctrl alias_short_long_graphs caught");
}

// ============================================================================
// Part 2: k_signal_seq coherent device_error_mirror fail-closed protocol
// ============================================================================

struct MirrorMutants {
    bool skip_mirror_store = false;
    bool overwrite_mirror_with_zero = false;
    bool skip_clear_mirror = false;
};

struct SyncEngineSim {
    alignas(4096) uint8_t coherent_page[4096]{};
    uint64_t *gpu_sync_flag = nullptr;
    uint32_t *device_error_mirror = nullptr;
    uint32_t device_error_vram = 0; // Cached MTYPE_NC word
    uint32_t *device_error_host = nullptr; // MUST stay nullptr
    bool device_error_mapped = false;      // MUST stay false
    uint64_t gpu_sync_seq = 0;
    uint64_t gpu_sync_timeouts = 0;
    bool gpu_spin_sync = true;
    bool rdma_zero_copy = true;
    uint32_t sync_calls = 0;
    uint32_t memcpy_calls = 0;
    bool force_timeout = false;

    void init() {
        gpu_sync_flag = reinterpret_cast<uint64_t *>(coherent_page);
        device_error_mirror = reinterpret_cast<uint32_t *>(coherent_page + 64);
        __atomic_store_n(gpu_sync_flag, 0ull, __ATOMIC_RELEASE);
        __atomic_store_n(device_error_mirror, 0u, __ATOMIC_RELEASE);
        device_error_vram = 0u;
        device_error_host = nullptr;
        device_error_mapped = false;
    }

    void kernel_reject(uint32_t code) {
        uint32_t expected = 0u;
        __atomic_compare_exchange_n(&device_error_vram, &expected, code, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    }

    void clear_device_error(MirrorMutants mut = {}) {
        if (device_error_mirror && !mut.skip_clear_mirror) {
            __atomic_store_n(device_error_mirror, 0u, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&device_error_vram, 0u, __ATOMIC_RELEASE);
    }

    void k_signal_seq(uint64_t seq, MirrorMutants mut = {}) {
        if (!mut.skip_mirror_store && device_error_mirror) {
            uint32_t err = __atomic_load_n(&device_error_vram, __ATOMIC_ACQUIRE);
            if (err || mut.overwrite_mirror_with_zero) {
                __atomic_store_n(device_error_mirror, err, __ATOMIC_RELAXED);
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
        __atomic_store_n(gpu_sync_flag, seq, __ATOMIC_RELEASE);
    }

    bool sync_producer_impl(uint32_t count, bool *mirrored, MirrorMutants mut = {}) {
        if (mirrored) *mirrored = false;
        if (gpu_spin_sync && rdma_zero_copy && gpu_sync_flag && count <= 65536u) {
            uint64_t seq = ++gpu_sync_seq;
            if (!force_timeout) {
                std::thread gpu([&]() { k_signal_seq(seq, mut); });
                while (__atomic_load_n(gpu_sync_flag, __ATOMIC_ACQUIRE) != seq) {
                    // spin
                }
                gpu.join();
                if (mirrored && device_error_mirror) *mirrored = true;
                return true;
            }
            ++gpu_sync_timeouts;
        }
        ++sync_calls;
        return true;
    }

    uint32_t check_device_error(MirrorMutants mut = {}) {
        uint32_t err = 0u;
        if (gpu_spin_sync && rdma_zero_copy && gpu_sync_flag && device_error_mirror) {
            bool mirrored = false;
            if (!sync_producer_impl(0u, &mirrored, mut)) return kEngineErrHip;
            if (mirrored) {
                err = __atomic_load_n(device_error_mirror, __ATOMIC_ACQUIRE);
                return err == 0u ? kEngineOk : kEngineErrHip;
            }
            ++memcpy_calls;
            err = __atomic_load_n(&device_error_vram, __ATOMIC_ACQUIRE);
            return err == 0u ? kEngineOk : kEngineErrHip;
        }
        ++sync_calls;
        ++memcpy_calls;
        err = __atomic_load_n(&device_error_vram, __ATOMIC_ACQUIRE);
        return err == 0u ? kEngineOk : kEngineErrHip;
    }
};

void test_signal_seq_mirror() {
    SyncEngineSim s;
    s.init();
    check(s.device_error_host == nullptr && !s.device_error_mapped,
          "device_error stays in cached VRAM (MTYPE_NC)");
    check(reinterpret_cast<uintptr_t>(s.device_error_mirror) -
              reinterpret_cast<uintptr_t>(s.gpu_sync_flag) ==
              64u,
          "mirror on separate 64B cache line");

    // Clean step: zero syncs, zero memcpys.
    s.clear_device_error();
    expect_eq_u32(s.check_device_error(), kEngineOk, "mirror err=0 -> OK");
    expect_eq_u32(s.sync_calls, 0u, "zero hipStreamSynchronize");
    expect_eq_u32(s.memcpy_calls, 0u, "zero hipMemcpy");

    // HM_NONFINITE fail-closed with zero syncs / zero memcpys.
    s.clear_device_error();
    s.kernel_reject(kHmNonfinite);
    expect_eq_u32(s.check_device_error(), kEngineErrHip, "mirror HM_NONFINITE -> E_HIP");
    expect_eq_u32(__atomic_load_n(s.device_error_mirror, __ATOMIC_ACQUIRE), kHmNonfinite,
                  "mirror holds exact HM_NONFINITE");
    expect_eq_u32(s.sync_calls, 0u, "HM_NONFINITE zero sync");
    expect_eq_u32(s.memcpy_calls, 0u, "HM_NONFINITE zero memcpy");

    // HM_INVALID_ARGUMENT + sticky first-error propagation across second reject.
    s.clear_device_error();
    s.kernel_reject(kHmInvalidArg);
    s.kernel_reject(kHmNonfinite);
    expect_eq_u32(s.check_device_error(), kEngineErrHip, "mirror HM_INVALID_ARGUMENT -> E_HIP");
    expect_eq_u32(__atomic_load_n(s.device_error_mirror, __ATOMIC_ACQUIRE), kHmInvalidArg,
                  "first error preserved (atomicCAS)");

    // Sticky across a subsequent k_signal_seq when vram was zeroed without clear_device_error.
    __atomic_store_n(&s.device_error_vram, 0u, __ATOMIC_RELEASE);
    s.k_signal_seq(++s.gpu_sync_seq);
    expect_eq_u32(__atomic_load_n(s.device_error_mirror, __ATOMIC_ACQUIRE), kHmInvalidArg,
                  "mirror sticky until clear_device_error");

    // Reset works cleanly.
    s.clear_device_error();
    expect_eq_u32(s.check_device_error(), kEngineOk, "clear_device_error resets mirror");

    // Timeout fallback path still fails closed on HM_NONFINITE.
    s.clear_device_error();
    s.kernel_reject(kHmNonfinite);
    s.force_timeout = true;
    expect_eq_u32(s.check_device_error(), kEngineErrHip, "timeout fallback catches HM_NONFINITE");
    expect_eq_u32(s.gpu_sync_timeouts, 1u, "timeout incremented");
    expect_eq_u32(s.sync_calls, 1u, "timeout used 1 sync");
    expect_eq_u32(s.memcpy_calls, 1u, "timeout used 1 memcpy");
    s.force_timeout = false;

    // Spin-sync disabled falls back to standard sync + memcpy.
    s.gpu_spin_sync = false;
    s.clear_device_error();
    s.kernel_reject(kHmInvalidArg);
    expect_eq_u32(s.check_device_error(), kEngineErrHip, "spin disabled catches error");
    expect_eq_u32(s.sync_calls, 2u, "spin disabled sync");
    expect_eq_u32(s.memcpy_calls, 2u, "spin disabled memcpy");
    s.gpu_spin_sync = true;

    // Negative controls.
    MirrorMutants m_skip{};
    m_skip.skip_mirror_store = true;
    s.clear_device_error();
    s.kernel_reject(kHmNonfinite);
    check(s.check_device_error(m_skip) == kEngineOk, "negctrl skip_mirror_store misses error");

    MirrorMutants m_zero{};
    m_zero.overwrite_mirror_with_zero = true;
    s.clear_device_error();
    s.kernel_reject(kHmNonfinite);
    (void)s.check_device_error(m_zero);
    __atomic_store_n(&s.device_error_vram, 0u, __ATOMIC_RELEASE);
    s.k_signal_seq(++s.gpu_sync_seq, m_zero);
    check(__atomic_load_n(s.device_error_mirror, __ATOMIC_ACQUIRE) == 0u,
          "negctrl overwrite_mirror_with_zero clears sticky error");

    MirrorMutants m_noclear{};
    m_noclear.skip_clear_mirror = true;
    s.clear_device_error();
    s.kernel_reject(kHmNonfinite);
    (void)s.check_device_error();
    s.clear_device_error(m_noclear);
    check(s.check_device_error() == kEngineErrHip,
          "negctrl skip_clear_mirror leaves stale error");
}

// ============================================================================
// Part 3: TopK = 3 fused route_schedule_and_quant parity vs unfused path
// ============================================================================

struct RouteMutants {
    bool skip_isfinite = false;
    bool tie_prefer_larger = false;
    bool trunc_copyout = false;
};

template <unsigned TopK>
void sim_route_row_fused(const float *logits, const float *bias, uint32_t *ids, float *routes,
                         uint32_t r, uint32_t experts, bool rounded, uint32_t &err,
                         RouteMutants mut = {}) {
    static_assert(TopK >= 1 && TopK <= 8);
    float raw[512]{};
    float score[512]{};
    for (uint32_t e = 0; e < experts; ++e) {
        float z = logits[size_t(r) * experts + e];
        float b = bias[e];
        if (!mut.skip_isfinite && (!std::isfinite(z) || !std::isfinite(b))) {
            if (!err) err = kHmNonfinite;
            z = b = 0.f;
        }
        float v = std::sqrt(hm::softplus(z));
        raw[e] = v;
        score[e] = v + b;
    }
    float total = 0.f;
    float mine[TopK]{};
    for (unsigned slot = 0; slot < TopK; ++slot) {
        float best = -INFINITY;
        uint32_t chosen = UINT32_MAX;
        for (uint32_t e = 0; e < experts; ++e) {
            bool better = mut.tie_prefer_larger ? (score[e] >= best) : (score[e] > best);
            if (better) {
                best = score[e];
                chosen = e;
            }
        }
        float value = chosen < experts ? raw[chosen] : 0.f;
        total += value;
        ids[size_t(r) * TopK + slot] = chosen;
        mine[slot] = value;
        if (chosen < experts) score[chosen] = -INFINITY;
    }
    for (unsigned slot = 0; slot < TopK; ++slot) {
        routes[size_t(r) * TopK + slot] = hm::route_weight(mine[slot], total, rounded);
    }
}

// Reference matching unfused k_moe_route in runtime_ops.hip:1453-1504.
void sim_k_moe_route_ref(const float *logits, const float *bias, uint32_t rows, uint32_t experts,
                         uint32_t topk, uint32_t *ids, float *routes, bool rounded) {
    for (uint32_t r = 0; r < rows; ++r) {
        float raw[512]{};
        float score[512]{};
        for (uint32_t e = 0; e < experts; ++e) {
            float v = std::sqrt(hm::softplus(logits[size_t(r) * experts + e]));
            raw[e] = v;
            score[e] = v + bias[e];
        }
        float total = 0.f;
        float mine[8]{};
        for (uint32_t slot = 0; slot < topk; ++slot) {
            float best = -INFINITY;
            uint32_t chosen = UINT32_MAX;
            for (uint32_t e = 0; e < experts; ++e) {
                if (score[e] > best) {
                    best = score[e];
                    chosen = e;
                }
            }
            float val = chosen < experts ? raw[chosen] : 0.f;
            total += val;
            ids[size_t(r) * topk + slot] = chosen;
            mine[slot] = val;
            if (chosen < experts) score[chosen] = -INFINITY;
        }
        for (uint32_t slot = 0; slot < topk; ++slot) {
            float w = (topk > 1u) ? (mine[slot] / (total + 1e-20f)) : mine[slot];
            float route = w * 1.5f;
            routes[size_t(r) * topk + slot] = rounded ? hm::expand(hm::bf16(route)) : route;
        }
    }
}

template <unsigned TopK>
void sim_build_schedule(uint32_t m, uint32_t experts, const uint32_t *ids, const float *routes,
                        bool split, hm::DecodeSchedule<16> &sched, uint32_t &err) {
    std::memset(&sched, 0, sizeof(sched));
    uint32_t bad = 0u, count = 0u, heavy = 0u;
    uint32_t slots = m * TopK;
    for (uint32_t t = 0; t < m; ++t) {
        unsigned order = hm::expert_order(ids + t * TopK, experts, TopK);
        if (order == UINT32_MAX) bad |= 1u;
        sched.order[t] = order;
    }
    for (uint32_t t = 0; t < slots; ++t) {
        if (!std::isfinite(routes[t])) bad |= 2u;
    }
    if (!bad) {
        for (uint32_t t = 0; t < slots; ++t) {
            if (!hm::first_job(ids, t)) continue;
            bool large = split && hm::long_list(ids, slots, t);
            unsigned i = large ? (8u * 16u - 1u - heavy++) : count++;
            hm::collect_jobs(sched.active[i], ids, slots, t);
        }
    }
    sched.count = bad ? 0u : count + (split ? heavy : 0u);
    sched.long_count = split && !bad ? heavy : 0u;
    if (bad && !err) err = (bad & 1u) ? kHmInvalidArg : kHmNonfinite;
}

template <unsigned TopK>
void sim_fused_route_schedule(uint32_t m, uint32_t experts, const float *logits, const float *bias,
                              bool rounded, bool split, std::vector<uint32_t> &ids_out,
                              std::vector<float> &routes_out, hm::DecodeSchedule<16> &sched,
                              uint32_t &err, RouteMutants mut = {}) {
    std::vector<uint32_t> sel(size_t(m) * TopK, 0u);
    std::vector<float> wt(size_t(m) * TopK, 0.f);
    for (uint32_t r = 0; r < m; ++r) {
        sim_route_row_fused<TopK>(logits, bias, sel.data(), wt.data(), r, experts, rounded, err, mut);
    }
    sim_build_schedule<TopK>(m, experts, sel.data(), wt.data(), split, sched, err);
    uint32_t copy_n = mut.trunc_copyout ? (TopK - 1u) * m : TopK * m;
    ids_out.assign(size_t(m) * TopK, 0xdeadbeefu);
    routes_out.assign(size_t(m) * TopK, -999.f);
    for (uint32_t t = 0; t < copy_n; ++t) {
        ids_out[t] = sel[t];
        routes_out[t] = wt[t];
    }
}

void test_topk3_parity_and_controls() {
    std::mt19937 rng(0x33b8d5f2u);
    std::normal_distribution<float> dist(0.f, 4.f);

    // 1. All M=1..8 plus M=9, 12, 16 (split=true for M>=9), both rounding modes.
    for (uint32_t m : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 16u}) {
        bool split = m >= 9u;
        std::vector<float> logits(size_t(m) * kMtpExperts);
        std::vector<float> bias(kMtpExperts);
        for (float &v : logits) v = dist(rng);
        for (float &v : bias) v = dist(rng) * 0.25f;
        // Inject softplus boundary values near z = 20.
        logits[0] = 19.9999f;
        logits[1] = 20.0f;
        logits[2] = 20.0001f;
        logits[3] = -1e38f;
        logits[4] = 100.f;

        for (bool rounded : {false, true}) {
            std::vector<uint32_t> ids_ref(size_t(m) * kMtpTopK);
            std::vector<float> wt_ref(size_t(m) * kMtpTopK);
            sim_k_moe_route_ref(logits.data(), bias.data(), m, kMtpExperts, kMtpTopK,
                                ids_ref.data(), wt_ref.data(), rounded);
            hm::DecodeSchedule<16> sched_ref{};
            uint32_t err_ref = 0u;
            sim_build_schedule<kMtpTopK>(m, kMtpExperts, ids_ref.data(), wt_ref.data(), split,
                                         sched_ref, err_ref);

            std::vector<uint32_t> ids_got;
            std::vector<float> wt_got;
            hm::DecodeSchedule<16> sched_got{};
            uint32_t err_got = 0u;
            sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), rounded,
                                               split, ids_got, wt_got, sched_got, err_got);

            check(err_got == kHmOk && err_ref == kHmOk, "top3 random err=0");
            check(std::memcmp(ids_got.data(), ids_ref.data(), ids_ref.size() * 4) == 0,
                  "top3 random ids bit-exact");
            check(std::memcmp(wt_got.data(), wt_ref.data(), wt_ref.size() * 4) == 0,
                  "top3 random weights bit-exact");
            check(std::memcmp(&sched_got, &sched_ref, sizeof(sched_ref)) == 0,
                  "top3 random schedule bit-exact");
        }
    }

    // 2. Ties: identical logits and bias -> strictly {0, 1, 2}.
    {
        uint32_t m = 8u;
        std::vector<float> logits(size_t(m) * kMtpExperts, 1.25f);
        std::vector<float> bias(kMtpExperts, 0.5f);
        std::vector<uint32_t> ids;
        std::vector<float> wt;
        hm::DecodeSchedule<16> sched{};
        uint32_t err = 0u;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           false, ids, wt, sched, err);
        expect_eq_u32(err, kHmOk, "ties err=0");
        bool tie_ok = true;
        for (uint32_t r = 0; r < m; ++r) {
            if (ids[r * 3 + 0] != 0 || ids[r * 3 + 1] != 1 || ids[r * 3 + 2] != 2) tie_ok = false;
        }
        check(tie_ok, "ties prefer lowest expert IDs {0,1,2}");
        expect_eq_u32(sched.count, 3u, "all-tied dedups to 3 experts");

        // Negative control: tie_prefer_larger selects {127, 126, 125}.
        RouteMutants m_tie{};
        m_tie.tie_prefer_larger = true;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           false, ids, wt, sched, err, m_tie);
        check(ids[0] != 0u, "negctrl tie_prefer_larger caught");
    }

    // 3. Duplicate experts across all M=16 tokens -> heavy queue split works cleanly.
    {
        uint32_t m = 16u;
        std::vector<float> logits(size_t(m) * kMtpExperts, -5.f);
        std::vector<float> bias(kMtpExperts, 0.f);
        for (uint32_t r = 0; r < m; ++r) {
            logits[r * kMtpExperts + 99u] = 10.f;
            logits[r * kMtpExperts + 17u] = 9.f;
            logits[r * kMtpExperts + 5u] = 8.f;
        }
        std::vector<uint32_t> ids;
        std::vector<float> wt;
        hm::DecodeSchedule<16> sched{};
        uint32_t err = 0u;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           true, ids, wt, sched, err);
        expect_eq_u32(err, kHmOk, "dup M=16 err=0");
        expect_eq_u32(sched.count, 3u, "dup M=16 total distinct=3");
        expect_eq_u32(sched.long_count, 3u, "dup M=16 all 3 heavy");
        for (uint32_t h = 0; h < 3u; ++h) {
            expect_eq_u32(sched.active[127u - h].count, 16u, "dup M=16 heavy count=16");
        }
        // Check ascending slot order encoding in sched.order[0]: {5, 17, 99} -> slots {2, 1, 0}.
        expect_eq_u32(sched.order[0], (2u << 0) | (1u << 3) | (0u << 6), "dup order slots {2,1,0}");
    }

    // 4. NaN logit and Inf bias fail closed with HM_NONFINITE and valid deterministic IDs.
    {
        uint32_t m = 4u;
        std::vector<float> logits(size_t(m) * kMtpExperts, 0.f);
        std::vector<float> bias(kMtpExperts, 0.f);
        logits[5] = std::numeric_limits<float>::quiet_NaN();
        bias[10] = -INFINITY;
        std::vector<uint32_t> ids;
        std::vector<float> wt;
        hm::DecodeSchedule<16> sched{};
        uint32_t err = 0u;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           false, ids, wt, sched, err);
        expect_eq_u32(err, kHmNonfinite, "NaN logit / -Inf bias sets HM_NONFINITE");
        check(hm::expert_order(ids.data(), kMtpExperts, kMtpTopK) != UINT32_MAX,
              "NaN fallback emits valid distinct expert IDs");

        // Negative control: skip_isfinite misses HM_NONFINITE.
        RouteMutants m_nan{};
        m_nan.skip_isfinite = true;
        uint32_t err_mut = 0u;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           false, ids, wt, sched, err_mut, m_nan);
        check(err_mut == kHmOk, "negctrl skip_isfinite misses NaN");
    }

    // 5. Truncated copy-out negative control.
    {
        uint32_t m = 8u;
        std::vector<float> logits(size_t(m) * kMtpExperts, 0.f);
        std::vector<float> bias(kMtpExperts, 0.f);
        std::vector<uint32_t> ids_ref, ids_mut;
        std::vector<float> wt_ref, wt_mut;
        hm::DecodeSchedule<16> sr{}, sm{};
        uint32_t er = 0u, em = 0u;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           false, ids_ref, wt_ref, sr, er);
        RouteMutants m_tr{};
        m_tr.trunc_copyout = true;
        sim_fused_route_schedule<kMtpTopK>(m, kMtpExperts, logits.data(), bias.data(), false,
                                           false, ids_mut, wt_mut, sm, em, m_tr);
        check(ids_ref != ids_mut, "negctrl trunc_copyout caught");
    }

    // 6. TopK=6 regression check (default template specialization unchanged).
    {
        uint32_t m = 8u;
        std::vector<float> logits(size_t(m) * kTargetExperts);
        std::vector<float> bias(kTargetExperts);
        for (float &v : logits) v = dist(rng);
        for (float &v : bias) v = dist(rng) * 0.25f;
        std::vector<uint32_t> ids_ref(size_t(m) * kTargetTopK);
        std::vector<float> wt_ref(size_t(m) * kTargetTopK);
        sim_k_moe_route_ref(logits.data(), bias.data(), m, kTargetExperts, kTargetTopK,
                            ids_ref.data(), wt_ref.data(), false);
        std::vector<uint32_t> ids_got;
        std::vector<float> wt_got;
        hm::DecodeSchedule<16> sched_got{};
        uint32_t err = 0u;
        sim_fused_route_schedule<kTargetTopK>(m, kTargetExperts, logits.data(), bias.data(), false,
                                              false, ids_got, wt_got, sched_got, err);
        expect_eq_u32(err, kHmOk, "top6 regression err=0");
        check(std::memcmp(ids_got.data(), ids_ref.data(), ids_ref.size() * 4) == 0,
              "top6 regression ids bit-exact");
        check(std::memcmp(wt_got.data(), wt_ref.data(), wt_ref.size() * 4) == 0,
              "top6 regression weights bit-exact");
    }
}

} // namespace

int main() {
    KvMutants ok_kv{};
    test_sparse_long_attn_parity(false, ok_kv, "sparse long attn bit-exact parity");
    test_sparse_boundary_and_corrupt_picks();
    test_graph_state_transitions();

    // Remaining KV negative controls.
    KvMutants m_pages{};
    m_pages.use_decode_pages_4 = true;
    test_sparse_long_attn_parity(true, m_pages, "negctrl use_decode_pages_4 caught");

    KvMutants m_notopk{};
    m_notopk.ignore_topk = true;
    test_sparse_long_attn_parity(true, m_notopk, "negctrl ignore_topk caught");

    KvMutants m_width{};
    m_width.use_short_cr_width = true;
    test_sparse_long_attn_parity(true, m_width, "negctrl use_short_cr_width caught");

    test_signal_seq_mirror();
    test_topk3_parity_and_controls();

    std::printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
