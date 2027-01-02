#include "dspine2_save_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {

using namespace hmrt::dspine2_save_batch;

int g_checks = 0;
int g_failures = 0;

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                   \
            ++g_failures;                                                                          \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define CHECK_BOOL(expr)                                                                           \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                   \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

constexpr uint32_t kTestHidden = 5120u;
constexpr uint32_t kTestKVDim = 512u;
constexpr uint32_t kTestAuxLayers = 4u;
constexpr uint32_t kTestAuxRank = 1024u;
constexpr uint32_t kTestWindow = 128u;
constexpr uint32_t kTestAttnOutRows = 8192u;
constexpr uint32_t kTestRdmaChunkElems = 4096u * 5120u;
constexpr size_t kTestTmpBf16Bytes = 64u << 20;
constexpr size_t kTestTmpF32Bytes = 32u * 1024u * 1024u;

constexpr SaveBatchLimits kProdLimits{
    kTestHidden,
    kTestKVDim,
    kTestAuxLayers,
    kTestAuxRank,
    kTestHidden,
    kTestWindow,
    kTestAttnOutRows,
    kTestRdmaChunkElems,
    kTestTmpBf16Bytes,
    kTestTmpF32Bytes,
};

// Small deterministic dimensions for bit-for-bit simulated kernel execution.
constexpr uint32_t kSimHidden = 16u;
constexpr uint32_t kSimKVDim = 8u;
constexpr uint32_t kSimAuxLayers = 4u;
constexpr uint32_t kSimAuxRank = 4u;
constexpr uint32_t kSimWindow = 128u;
constexpr uint32_t kSimTopK = 4u;
constexpr uint32_t kSimNumSlots = 16u;
constexpr uint32_t kSimNumPrefixes = 16u;

struct SimState {
    uint32_t hidden = kSimHidden;
    uint32_t kv_dim = kSimKVDim;
    uint32_t aux_layers = kSimAuxLayers;
    uint32_t aux_rank = kSimAuxRank;
    uint32_t window = kSimWindow;
    uint32_t topk = kSimTopK;
    uint32_t total_step_rows = 0;

    // Input tensors (immutable during save).
    std::vector<uint32_t> main_hidden;     // [total_step_rows, aux_layers, hidden]
    std::vector<uint32_t> x_norm;          // [total_step_rows, hidden]
    std::vector<uint32_t> row_pos;         // [total_step_rows]
    std::vector<uint32_t> l36_topk;        // [total_step_rows, topk]
    std::vector<uint32_t> l32_topk;        // [total_step_rows, topk]
    std::vector<uint32_t> live_target_win; // [slots, window, kv_dim]
    std::vector<uint32_t> prefix_win;      // [prefixes, window, kv_dim]

    // Weights (per-stage distinct deterministic salt).
    uint32_t w_aux_down = 0x101u;
    uint32_t w_aux_gate = 0x202u;
    uint32_t w_aux_up = 0x303u;
    std::array<uint32_t, 3> w_swa_in{{0x401u, 0x402u, 0x403u}};
    std::array<uint32_t, 3> w_swa_wkv{{0x501u, 0x502u, 0x503u}};
    std::array<uint32_t, 3> w_swa_norm{{0x601u, 0x602u, 0x603u}};
    std::array<uint32_t, 3> w_swa_gate{{0x701u, 0x702u, 0x703u}};

    // Mutable output state.
    std::vector<uint32_t> dfly_window;     // [slots, 3, window, kv_dim]
    std::vector<uint32_t> dfly_prev_x;     // [slots, hidden]
    std::vector<uint32_t> dfly_prev_topk;  // [slots, 3 * topk]
    std::vector<uint32_t> dfly_prev_pos;   // [slots]
    std::vector<uint8_t> dfly_prev_valid;  // [slots]
    std::vector<uint32_t> prefix_hidden;   // [prefixes, hidden]
    std::vector<uint32_t> prefix_topk;     // [prefixes, 3 * topk]
    std::vector<uint32_t> prefix_dfly_win; // [prefixes, 3, window, kv_dim]

    // Scratch & telemetry.
    std::vector<uint32_t> tmp_bf16;
    std::vector<uint32_t> tmp_f32;
    std::vector<uint32_t> attn_out_x;
    std::vector<uint32_t> swa_tmp;
    std::vector<uint32_t> rdma_slot_buf;
    bool rdma_slot_live = false;
    uint32_t rdma_slot_elems = 0;
    uint32_t aux_allreduces = 0;
    uint32_t swa_allreduces = 0;
    uint32_t record_consumed_calls = 0;
    uint32_t weight_gemm_calls = 0;
    uint32_t max_rows_seen = 0;
    bool oob_error = false;
    bool lifetime_error = false;
};

struct SimReq {
    uint32_t seq_slot = 0;
    uint32_t first = 0;
    uint32_t count = 0;
    bool spec_verify = false;
    std::vector<CaptureEntry> captures;
};

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline uint32_t row_op_aux_cat(const uint32_t *aux_row, uint32_t aux_layers, uint32_t hidden,
                               uint32_t c) {
    return mix32(aux_row[c] ^ (aux_layers * 17u) ^ (hidden * 3u) ^ 0xA01u);
}
inline uint32_t row_op_down(const uint32_t *aux_cat_row, uint32_t aux_cols, uint32_t c, uint32_t w) {
    uint32_t h = w ^ c;
    for (uint32_t k = 0; k < aux_cols; ++k) h = mix32(h ^ aux_cat_row[k]);
    return h;
}
inline uint32_t row_op_l40(const uint32_t *x_row, uint32_t hidden, uint32_t c) {
    return mix32(x_row[c] ^ (hidden * 5u) ^ 0xB02u);
}
inline uint32_t row_op_gate(const uint32_t *l40_row, uint32_t hidden, uint32_t c, uint32_t w) {
    uint32_t h = w ^ c;
    for (uint32_t k = 0; k < hidden; ++k) h = mix32(h ^ l40_row[k]);
    return h;
}
inline uint32_t row_op_act(uint32_t a, uint32_t g, uint32_t c) {
    return mix32(a ^ mix32(g + c) ^ 0xC03u);
}
inline uint32_t row_op_up(const uint32_t *a_row, uint32_t rank, uint32_t c, uint32_t w) {
    uint32_t h = w ^ c;
    for (uint32_t k = 0; k < rank; ++k) h = mix32(h ^ a_row[k]);
    return h;
}
inline uint32_t row_op_allreduce(uint32_t local_val) { return mix32(local_val ^ 0xD04u); }
inline uint32_t row_op_add(uint32_t x, uint32_t d) { return x ^ d; }
inline uint32_t row_op_swa_proj(const uint32_t *fused_row, uint32_t hidden, uint32_t c,
                                uint32_t win_s, uint32_t wwkv_s) {
    uint32_t h = win_s ^ wwkv_s ^ c;
    for (uint32_t k = 0; k < hidden; ++k) h = mix32(h ^ fused_row[k]);
    return h;
}
inline uint32_t row_op_scatter(uint32_t tgt, uint32_t swa_val, uint32_t wn, uint32_t wg,
                               uint32_t pos) {
    return mix32(tgt ^ swa_val ^ wn ^ wg ^ (pos * 131u));
}

SimState make_sim_state(uint32_t total_rows, uint32_t max_chunk_rows, uint64_t seed) {
    SimState st;
    st.total_step_rows = total_rows;
    std::mt19937 rng{static_cast<uint32_t>(seed)};
    auto fill = [&](std::vector<uint32_t> &v, size_t n) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng();
    };
    fill(st.main_hidden, size_t(total_rows) * st.aux_layers * st.hidden);
    fill(st.x_norm, size_t(total_rows) * st.hidden);
    st.row_pos.resize(total_rows);
    for (uint32_t r = 0; r < total_rows; ++r) st.row_pos[r] = 50u + r * 3u;
    fill(st.l36_topk, size_t(total_rows) * st.topk);
    fill(st.l32_topk, size_t(total_rows) * st.topk);
    fill(st.live_target_win, size_t(kSimNumSlots) * st.window * st.kv_dim);
    fill(st.prefix_win, size_t(kSimNumPrefixes) * st.window * st.kv_dim);

    st.dfly_window.assign(size_t(kSimNumSlots) * 3u * st.window * st.kv_dim, 0u);
    st.dfly_prev_x.assign(size_t(kSimNumSlots) * st.hidden, 0u);
    st.dfly_prev_topk.assign(size_t(kSimNumSlots) * 3u * st.topk, 0u);
    for (size_t i = 0; i < st.dfly_prev_topk.size(); ++i) st.dfly_prev_topk[i] = rng();
    st.dfly_prev_pos.assign(kSimNumSlots, 0u);
    st.dfly_prev_valid.assign(kSimNumSlots, 0u);
    st.prefix_hidden.assign(size_t(kSimNumPrefixes) * st.hidden, 0u);
    st.prefix_topk.assign(size_t(kSimNumPrefixes) * 3u * st.topk, 0u);
    for (size_t i = 0; i < st.prefix_topk.size(); ++i) st.prefix_topk[i] = rng();
    st.prefix_dfly_win.assign(size_t(kSimNumPrefixes) * 3u * st.window * st.kv_dim, 0u);

    const size_t bf16_per_row = (size_t(st.aux_layers) + 4u) * st.hidden + 2u * st.aux_rank;
    const size_t f32_per_row = std::max(size_t(st.hidden), size_t(3u) * st.kv_dim);
    st.tmp_bf16.assign(size_t(max_chunk_rows) * bf16_per_row, 0xdeadbeefu);
    st.tmp_f32.assign(size_t(max_chunk_rows) * f32_per_row, 0xdeadbeefu);
    st.attn_out_x.assign(size_t(total_rows + max_chunk_rows) * st.hidden, 0xdeadbeefu);
    st.swa_tmp.assign(size_t(3u) * max_chunk_rows * st.kv_dim, 0xdeadbeefu);
    st.rdma_slot_buf.clear();
    return st;
}

void sim_union_l32_l36(const uint32_t *l36, const uint32_t *l32, uint32_t *out, uint32_t topk) {
    // Snapshot inputs to allow in-place out == l36 (matches single-run behavior).
    std::vector<uint32_t> a(l36, l36 + topk), b(l32, l32 + topk);
    for (uint32_t i = 0; i < topk; ++i) out[i] = mix32(a[i] ^ (b[i] << 1));
    for (uint32_t i = topk; i < 3u * topk; ++i) out[i] = 0xffffffffu;
}

void sim_run_single(SimState &st, const SimReq &req, bool mapped) {
    if (!req.count) return;
    auto run_window = [&](uint32_t win_first, uint32_t win_n, uint32_t *hidden_dst,
                          const uint32_t *target_win_base) {
        if (!win_n) return;
        st.max_rows_seen = std::max(st.max_rows_seen, win_n);
        if (st.rdma_slot_live) st.lifetime_error = true;

        std::vector<uint32_t> aux_cat(size_t(win_n) * st.aux_layers * st.hidden);
        std::vector<uint32_t> a_lat(size_t(win_n) * st.aux_rank);
        std::vector<uint32_t> l40(size_t(win_n) * st.hidden);
        std::vector<uint32_t> g_lat(size_t(win_n) * st.aux_rank);
        std::vector<uint32_t> aux_local(size_t(win_n) * st.hidden);
        std::vector<uint32_t> aux_out(size_t(win_n) * st.hidden);
        std::vector<uint32_t> fused(size_t(win_n) * st.hidden);

        for (uint32_t r = 0; r < win_n; ++r) {
            const uint32_t gr = win_first + r;
            for (uint32_t c = 0; c < st.aux_layers * st.hidden; ++c)
                aux_cat[size_t(r) * st.aux_layers * st.hidden + c] =
                    row_op_aux_cat(&st.main_hidden[size_t(gr) * st.aux_layers * st.hidden],
                                   st.aux_layers, st.hidden, c);
            for (uint32_t c = 0; c < st.aux_rank; ++c)
                a_lat[size_t(r) * st.aux_rank + c] =
                    row_op_down(&aux_cat[size_t(r) * st.aux_layers * st.hidden],
                                st.aux_layers * st.hidden, c, st.w_aux_down);
            for (uint32_t c = 0; c < st.hidden; ++c)
                l40[size_t(r) * st.hidden + c] =
                    row_op_l40(&st.x_norm[size_t(gr) * st.hidden], st.hidden, c);
            for (uint32_t c = 0; c < st.aux_rank; ++c)
                g_lat[size_t(r) * st.aux_rank + c] =
                    row_op_gate(&l40[size_t(r) * st.hidden], st.hidden, c, st.w_aux_gate);
            for (uint32_t c = 0; c < st.aux_rank; ++c)
                a_lat[size_t(r) * st.aux_rank + c] = row_op_act(
                    a_lat[size_t(r) * st.aux_rank + c], g_lat[size_t(r) * st.aux_rank + c], c);
            for (uint32_t c = 0; c < st.hidden; ++c) {
                aux_local[size_t(r) * st.hidden + c] =
                    row_op_up(&a_lat[size_t(r) * st.aux_rank], st.aux_rank, c, st.w_aux_up);
                aux_out[size_t(r) * st.hidden + c] =
                    row_op_allreduce(aux_local[size_t(r) * st.hidden + c]);
                fused[size_t(r) * st.hidden + c] = row_op_add(
                    st.x_norm[size_t(gr) * st.hidden + c], aux_out[size_t(r) * st.hidden + c]);
            }
        }
        st.weight_gemm_calls += 3u;
        ++st.aux_allreduces;
        if (mapped) ++st.record_consumed_calls;

        std::vector<uint32_t> swa_out(size_t(3u) * win_n * st.kv_dim);
        for (uint32_t s = 0; s < 3u; ++s) {
            for (uint32_t r = 0; r < win_n; ++r) {
                for (uint32_t c = 0; c < st.kv_dim; ++c) {
                    const uint32_t lv = row_op_swa_proj(&fused[size_t(r) * st.hidden], st.hidden, c,
                                                        st.w_swa_in[s], st.w_swa_wkv[s]);
                    swa_out[(size_t(s) * win_n + r) * st.kv_dim + c] = row_op_allreduce(lv);
                }
            }
        }
        st.weight_gemm_calls += 3u;
        ++st.swa_allreduces;
        for (uint32_t s = 0; s < 3u; ++s) {
            uint32_t *ring =
                &st.dfly_window[(size_t(req.seq_slot) * 3u + s) * st.window * st.kv_dim];
            for (uint32_t r = 0; r < win_n; ++r) {
                const uint32_t pos = st.row_pos[win_first + r];
                const uint32_t slot_pos = pos % st.window;
                const uint32_t *tgt = &target_win_base[size_t(slot_pos) * st.kv_dim];
                uint32_t *dst = &ring[size_t(slot_pos) * st.kv_dim];
                for (uint32_t c = 0; c < st.kv_dim; ++c) {
                    dst[c] = row_op_scatter(tgt[c],
                                            swa_out[(size_t(s) * win_n + r) * st.kv_dim + c],
                                            st.w_swa_norm[s], st.w_swa_gate[s], pos);
                }
            }
        }
        if (mapped) ++st.record_consumed_calls;
        if (hidden_dst) {
            std::memcpy(hidden_dst, &fused[size_t(win_n - 1u) * st.hidden],
                        st.hidden * sizeof(uint32_t));
        }
    };

    const uint32_t *live_target = &st.live_target_win[size_t(req.seq_slot) * st.window * st.kv_dim];
    uint32_t cut = 0;
    uint32_t last_cap_id = kNoId;
    const uint32_t start = st.row_pos[req.first];
    for (const auto &cap : req.captures) {
        if (cap.end <= start || cap.end > start + req.count) continue;
        const uint32_t span_end = cap.end - start;
        const uint32_t n = std::min<uint32_t>(span_end - cut, st.window);
        run_window(req.first + span_end - n, n, &st.prefix_hidden[size_t(cap.id) * st.hidden],
                   &st.prefix_win[size_t(cap.id) * st.window * st.kv_dim]);
        for (uint32_t s = 0; s < 3u; ++s) {
            const uint32_t *ring =
                &st.dfly_window[(size_t(req.seq_slot) * 3u + s) * st.window * st.kv_dim];
            uint32_t *pdst =
                &st.prefix_dfly_win[(size_t(cap.id) * 3u + s) * st.window * st.kv_dim];
            std::memcpy(pdst, ring, size_t(st.window) * st.kv_dim * sizeof(uint32_t));
        }
        uint32_t *ptopk = &st.prefix_topk[size_t(cap.id) * 3u * st.topk];
        sim_union_l32_l36(ptopk, ptopk + st.topk, ptopk, st.topk);
        cut = span_end;
        last_cap_id = cap.id;
    }

    const uint32_t tail_n = std::min<uint32_t>(req.count - cut, st.window);
    if (tail_n) {
        run_window(req.first + req.count - tail_n, tail_n,
                   &st.dfly_prev_x[size_t(req.seq_slot) * st.hidden], live_target);
    } else if (last_cap_id != kNoId) {
        std::memcpy(&st.dfly_prev_x[size_t(req.seq_slot) * st.hidden],
                    &st.prefix_hidden[size_t(last_cap_id) * st.hidden],
                    st.hidden * sizeof(uint32_t));
    }

    const uint32_t row = req.first + req.count - 1u;
    uint32_t *dst_topk = &st.dfly_prev_topk[size_t(req.seq_slot) * 3u * st.topk];
    if (req.spec_verify) {
        sim_union_l32_l36(&st.l36_topk[size_t(row) * st.topk], &st.l32_topk[size_t(row) * st.topk],
                          dst_topk, st.topk);
    } else {
        sim_union_l32_l36(dst_topk, dst_topk + st.topk, dst_topk, st.topk);
    }
    st.dfly_prev_pos[req.seq_slot] = st.row_pos[row];
    st.dfly_prev_valid[req.seq_slot] = 1u;
}

bool sim_run_batch(SimState &st, std::span<const SimReq> reqs, uint32_t max_chunk_rows,
                   bool mapped, size_t *out_chunks = nullptr,
                   std::vector<bool> *out_contig = nullptr) {
    std::array<SaveRequestDesc, kMaxSaveRequests> descs{};
    std::array<CaptureEntry, kMaxSaveWindows> cap_flat{};
    size_t cap_cursor = 0;
    CHECK_BOOL(reqs.size() <= descs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto &r = reqs[i];
        CHECK_BOOL(cap_cursor + r.captures.size() <= cap_flat.size());
        const size_t base = cap_cursor;
        for (const auto &c : r.captures) cap_flat[cap_cursor++] = c;
        descs[i] = SaveRequestDesc{
            r.count ? st.row_pos[r.first] : 0u,
            r.first,
            r.count,
            std::span<const CaptureEntry>(cap_flat.data() + base, r.captures.size()),
        };
    }

    SaveWindowPlanStorage<kMaxSaveWindows> plan{};
    const auto pst = plan_save_windows(std::span<const SaveRequestDesc>(descs.data(), reqs.size()),
                                       st.window, plan);
    CHECK_BOOL(pst == PlanStatus::Ok);
    if (plan.win_count <= 1u) {
        for (const auto &r : reqs) sim_run_single(st, r, mapped);
        if (out_chunks) *out_chunks = plan.win_count;
        return true;
    }

    ChunkCursor cursor{};
    ChunkPlan chunk{};
    size_t n_chunks = 0;
    while (next_chunk(plan, max_chunk_rows, cursor, chunk)) {
        ++n_chunks;
        if (out_contig) out_contig->push_back(chunk.contiguous);
        const uint32_t total_n = chunk.total_n;
        CHECK_BOOL(total_n > 0u && total_n <= max_chunk_rows);
        st.max_rows_seen = std::max(st.max_rows_seen, total_n);

        // Verify tmp_bf16 / tmp_f32 / swa_tmp capacities directly.
        const size_t aux_cat_sz = size_t(total_n) * st.aux_layers * st.hidden;
        const size_t l40_sz = size_t(total_n) * st.hidden;
        const size_t a_lat_sz = size_t(total_n) * st.aux_rank;
        const size_t g_lat_sz = size_t(total_n) * st.aux_rank;
        const size_t fused_sz = size_t(total_n) * st.hidden;
        const size_t x_in_sz = size_t(total_n) * st.hidden;
        const size_t x_slice_sz = size_t(total_n) * st.hidden;
        if (aux_cat_sz + l40_sz + a_lat_sz + g_lat_sz + fused_sz + x_in_sz + x_slice_sz >
            st.tmp_bf16.size()) {
            st.oob_error = true;
            return false;
        }
        if (size_t(total_n) * st.hidden > st.tmp_f32.size() ||
            size_t(3u) * total_n * st.kv_dim > st.tmp_f32.size() ||
            size_t(3u) * total_n * st.kv_dim > st.swa_tmp.size()) {
            st.oob_error = true;
            return false;
        }

        uint32_t *aux_cat = st.tmp_bf16.data();
        uint32_t *l40 = aux_cat + aux_cat_sz;
        uint32_t *a_lat = l40 + l40_sz;
        uint32_t *g_lat = a_lat + a_lat_sz;
        uint32_t *fused = g_lat + g_lat_sz;

        if (chunk.contiguous) {
            for (uint32_t r = 0; r < total_n; ++r) {
                const uint32_t gr = chunk.first_row + r;
                for (uint32_t c = 0; c < st.aux_layers * st.hidden; ++c)
                    aux_cat[size_t(r) * st.aux_layers * st.hidden + c] =
                        row_op_aux_cat(&st.main_hidden[size_t(gr) * st.aux_layers * st.hidden],
                                       st.aux_layers, st.hidden, c);
                for (uint32_t c = 0; c < st.hidden; ++c)
                    l40[size_t(r) * st.hidden + c] =
                        row_op_l40(&st.x_norm[size_t(gr) * st.hidden], st.hidden, c);
            }
        } else {
            for (uint32_t si = 0; si < chunk.slice_count; ++si) {
                const auto &sl = chunk.slices[si];
                for (uint32_t r = 0; r < sl.win_n; ++r) {
                    const uint32_t gr = sl.win_first + r;
                    const uint32_t dr = sl.dst_off + r;
                    for (uint32_t c = 0; c < st.aux_layers * st.hidden; ++c)
                        aux_cat[size_t(dr) * st.aux_layers * st.hidden + c] =
                            row_op_aux_cat(&st.main_hidden[size_t(gr) * st.aux_layers * st.hidden],
                                           st.aux_layers, st.hidden, c);
                    for (uint32_t c = 0; c < st.hidden; ++c)
                        l40[size_t(dr) * st.hidden + c] =
                            row_op_l40(&st.x_norm[size_t(gr) * st.hidden], st.hidden, c);
                }
            }
        }

        if (st.rdma_slot_live) st.lifetime_error = true;
        for (uint32_t r = 0; r < total_n; ++r) {
            for (uint32_t c = 0; c < st.aux_rank; ++c)
                a_lat[size_t(r) * st.aux_rank + c] =
                    row_op_down(&aux_cat[size_t(r) * st.aux_layers * st.hidden],
                                st.aux_layers * st.hidden, c, st.w_aux_down);
            for (uint32_t c = 0; c < st.aux_rank; ++c)
                g_lat[size_t(r) * st.aux_rank + c] =
                    row_op_gate(&l40[size_t(r) * st.hidden], st.hidden, c, st.w_aux_gate);
            for (uint32_t c = 0; c < st.aux_rank; ++c)
                a_lat[size_t(r) * st.aux_rank + c] = row_op_act(
                    a_lat[size_t(r) * st.aux_rank + c], g_lat[size_t(r) * st.aux_rank + c], c);
        }
        uint32_t *aux_local = st.tmp_f32.data();
        if (mapped) {
            st.rdma_slot_buf.assign(size_t(total_n) * st.hidden, 0u);
            st.rdma_slot_live = true;
            st.rdma_slot_elems = total_n * st.hidden;
            aux_local = st.rdma_slot_buf.data();
        }
        for (uint32_t r = 0; r < total_n; ++r)
            for (uint32_t c = 0; c < st.hidden; ++c)
                aux_local[size_t(r) * st.hidden + c] =
                    row_op_up(&a_lat[size_t(r) * st.aux_rank], st.aux_rank, c, st.w_aux_up);
        st.weight_gemm_calls += 3u;
        ++st.aux_allreduces;
        uint32_t *delta = mapped ? st.rdma_slot_buf.data() : st.attn_out_x.data();
        for (size_t i = 0; i < size_t(total_n) * st.hidden; ++i)
            delta[i] = row_op_allreduce(aux_local[i]);

        if (chunk.contiguous) {
            for (size_t i = 0; i < size_t(total_n) * st.hidden; ++i)
                fused[i] = row_op_add(st.x_norm[size_t(chunk.first_row) * st.hidden + i], delta[i]);
        } else {
            for (uint32_t si = 0; si < chunk.slice_count; ++si) {
                const auto &sl = chunk.slices[si];
                for (uint32_t r = 0; r < sl.win_n; ++r) {
                    const uint32_t gr = sl.win_first + r;
                    const uint32_t dr = sl.dst_off + r;
                    for (uint32_t c = 0; c < st.hidden; ++c)
                        fused[size_t(dr) * st.hidden + c] =
                            row_op_add(st.x_norm[size_t(gr) * st.hidden + c],
                                       delta[size_t(dr) * st.hidden + c]);
                }
            }
        }
        if (mapped) {
            CHECK_BOOL(st.rdma_slot_live);
            st.rdma_slot_live = false;
            ++st.record_consumed_calls;
        }

        if (st.rdma_slot_live) st.lifetime_error = true;
        uint32_t *swa_local = st.tmp_f32.data();
        if (mapped) {
            st.rdma_slot_buf.assign(size_t(3u) * total_n * st.kv_dim, 0u);
            st.rdma_slot_live = true;
            st.rdma_slot_elems = 3u * total_n * st.kv_dim;
            swa_local = st.rdma_slot_buf.data();
        }
        for (uint32_t s = 0; s < 3u; ++s) {
            for (uint32_t r = 0; r < total_n; ++r)
                for (uint32_t c = 0; c < st.kv_dim; ++c)
                    swa_local[(size_t(s) * total_n + r) * st.kv_dim + c] =
                        row_op_swa_proj(&fused[size_t(r) * st.hidden], st.hidden, c, st.w_swa_in[s],
                                        st.w_swa_wkv[s]);
        }
        st.weight_gemm_calls += 3u;
        ++st.swa_allreduces;
        uint32_t *swa_all = mapped ? st.rdma_slot_buf.data() : st.swa_tmp.data();
        for (size_t i = 0; i < size_t(3u) * total_n * st.kv_dim; ++i)
            swa_all[i] = row_op_allreduce(swa_local[i]);

        for (uint32_t si = 0; si < chunk.slice_count; ++si) {
            const auto &sl = chunk.slices[si];
            const auto &w = plan.windows[sl.win_index];
            const auto &req = reqs[w.req_index];
            const uint32_t *target_base =
                w.prefix_id != kNoId ? &st.prefix_win[size_t(w.prefix_id) * st.window * st.kv_dim]
                                     : &st.live_target_win[size_t(req.seq_slot) * st.window * st.kv_dim];
            for (uint32_t s = 0; s < 3u; ++s) {
                uint32_t *ring =
                    &st.dfly_window[(size_t(req.seq_slot) * 3u + s) * st.window * st.kv_dim];
                const uint32_t *swa_slice =
                    swa_all + swa_slice_elem_offset(s, total_n, sl.dst_off, st.kv_dim);
                if (mapped && !st.rdma_slot_live) st.lifetime_error = true;
                for (uint32_t r = 0; r < sl.win_n; ++r) {
                    const uint32_t pos = st.row_pos[sl.win_first + r];
                    const uint32_t slot_pos = pos % st.window;
                    const uint32_t *tgt = &target_base[size_t(slot_pos) * st.kv_dim];
                    uint32_t *dst = &ring[size_t(slot_pos) * st.kv_dim];
                    for (uint32_t c = 0; c < st.kv_dim; ++c) {
                        dst[c] = row_op_scatter(tgt[c], swa_slice[size_t(r) * st.kv_dim + c],
                                                st.w_swa_norm[s], st.w_swa_gate[s], pos);
                    }
                }
            }
            if (!sl.is_win_end) continue;
            uint32_t *hidden_dst = w.prefix_id != kNoId
                                       ? &st.prefix_hidden[size_t(w.prefix_id) * st.hidden]
                                       : &st.dfly_prev_x[size_t(req.seq_slot) * st.hidden];
            std::memcpy(hidden_dst, &fused[size_t(sl.dst_off + sl.win_n - 1u) * st.hidden],
                        st.hidden * sizeof(uint32_t));
            if (w.prefix_id != kNoId) {
                for (uint32_t s = 0; s < 3u; ++s) {
                    const uint32_t *ring =
                        &st.dfly_window[(size_t(req.seq_slot) * 3u + s) * st.window * st.kv_dim];
                    uint32_t *pdst =
                        &st.prefix_dfly_win[(size_t(w.prefix_id) * 3u + s) * st.window * st.kv_dim];
                    std::memcpy(pdst, ring, size_t(st.window) * st.kv_dim * sizeof(uint32_t));
                }
                uint32_t *ptopk = &st.prefix_topk[size_t(w.prefix_id) * 3u * st.topk];
                sim_union_l32_l36(ptopk, ptopk + st.topk, ptopk, st.topk);
            }
            if (w.is_req_last) {
                const auto &ft = plan.tails[w.req_index];
                if (ft.copy_last_cap_id != kNoId) {
                    std::memcpy(&st.dfly_prev_x[size_t(req.seq_slot) * st.hidden],
                                &st.prefix_hidden[size_t(ft.copy_last_cap_id) * st.hidden],
                                st.hidden * sizeof(uint32_t));
                }
                uint32_t *dst_topk = &st.dfly_prev_topk[size_t(req.seq_slot) * 3u * st.topk];
                if (req.spec_verify) {
                    sim_union_l32_l36(&st.l36_topk[size_t(ft.last_row) * st.topk],
                                      &st.l32_topk[size_t(ft.last_row) * st.topk], dst_topk,
                                      st.topk);
                } else {
                    sim_union_l32_l36(dst_topk, dst_topk + st.topk, dst_topk, st.topk);
                }
                st.dfly_prev_pos[req.seq_slot] = st.row_pos[ft.last_row];
                st.dfly_prev_valid[req.seq_slot] = 1u;
            }
        }
        if (mapped) {
            CHECK_BOOL(st.rdma_slot_live);
            st.rdma_slot_live = false;
            ++st.record_consumed_calls;
        }
    }
    if (out_chunks) *out_chunks = n_chunks;
    return true;
}

bool states_equal(const SimState &a, const SimState &b) {
    return a.dfly_window == b.dfly_window && a.dfly_prev_x == b.dfly_prev_x &&
           a.dfly_prev_topk == b.dfly_prev_topk && a.dfly_prev_pos == b.dfly_prev_pos &&
           a.dfly_prev_valid == b.dfly_prev_valid && a.prefix_hidden == b.prefix_hidden &&
           a.prefix_topk == b.prefix_topk && a.prefix_dfly_win == b.prefix_dfly_win &&
           !a.oob_error && !b.oob_error && !a.lifetime_error && !b.lifetime_error &&
           !a.rdma_slot_live && !b.rdma_slot_live;
}

void test_env_parser() {
    bool flag = true;
    CHECK(parse_bool_flag(nullptr, flag) && !flag);
    flag = false;
    CHECK(parse_bool_flag("1", flag) && flag);
    CHECK(parse_bool_flag("0", flag) && !flag);
    for (const char *bad : {"", "2", "-1", "true", "false", "0x1", "1 ", " 1", "01", "10"}) {
        flag = true;
        CHECK(!parse_bool_flag(bad, flag));
        CHECK(flag);
    }
}

void test_workspace_limits() {
    CHECK(max_chunk_rows(kProdLimits) == 128u);

    SaveBatchLimits tp3 = kProdLimits;
    tp3.aux_rank_local = 352u;
    tp3.max_swa_cols = 1728u;
    CHECK(max_chunk_rows(tp3) == 128u);

    // Tight tmp_bf16 forces max_chunk_rows < 128.
    SaveBatchLimits tight_bf = kProdLimits;
    tight_bf.tmp_bf16_bytes = 86016u * 37u + 100u;
    CHECK(max_chunk_rows(tight_bf) == 37u);

    // Tight tmp_f32 forces max_chunk_rows < 128.
    SaveBatchLimits tight_f32 = kProdLimits;
    tight_f32.tmp_f32_bytes = 5120u * 4u * 19u + 4u;
    CHECK(max_chunk_rows(tight_f32) == 19u);

    // Tight rdma_chunk_elems.
    SaveBatchLimits tight_rdma = kProdLimits;
    tight_rdma.rdma_chunk_elems = 5120u * 12u + 5119u;
    CHECK(max_chunk_rows(tight_rdma) == 12u);

    // Invalid / zero / overflow bounds return 0.
    SaveBatchLimits zero_dim = kProdLimits;
    zero_dim.aux_rank_local = 0u;
    CHECK(max_chunk_rows(zero_dim) == 0u);
    SaveBatchLimits bad_swa = kProdLimits;
    bad_swa.max_swa_cols = kTestHidden + 1u;
    CHECK(max_chunk_rows(bad_swa) == 0u);
    SaveBatchLimits overflow_dim = kProdLimits;
    overflow_dim.hidden = std::numeric_limits<uint32_t>::max();
    overflow_dim.max_swa_cols = std::numeric_limits<uint32_t>::max();
    CHECK(max_chunk_rows(overflow_dim) == 0u);
}

void test_empty_and_s1_to_s8_exactness() {
    // Empty input.
    {
        SimState ref = make_sim_state(16u, 128u, 1u);
        SimState got = ref;
        size_t chunks = 99u;
        CHECK(sim_run_batch(got, {}, 128u, true, &chunks));
        CHECK(chunks == 0u);
        CHECK(states_equal(ref, got));
        CHECK(got.aux_allreduces == 0u && got.swa_allreduces == 0u);
    }

    // S = 1..8 contiguous plain steps (M = 1..8, and K=4 -> M=5 each, K=8 -> M=9 each).
    for (uint32_t s = 1u; s <= 8u; ++s) {
        for (uint32_t per_run : {1u, 5u, 9u}) {
            for (bool mapped : {false, true}) {
                const uint32_t total = s * per_run;
                SimState ref = make_sim_state(total, 128u, 100u + s * 31u + per_run);
                SimState got = ref;
                std::vector<SimReq> reqs;
                for (uint32_t i = 0; i < s; ++i)
                    reqs.push_back({i, i * per_run, per_run, false, {}});
                for (const auto &r : reqs) sim_run_single(ref, r, mapped);
                size_t chunks = 0u;
                std::vector<bool> contigs;
                CHECK(sim_run_batch(got, reqs, 128u, mapped, &chunks, &contigs));
                CHECK(states_equal(ref, got));
                CHECK(chunks == 1u);
                if (s == 1u) {
                    CHECK(got.aux_allreduces == 1u && got.swa_allreduces == 1u);
                    CHECK(got.weight_gemm_calls == 6u);
                } else {
                    CHECK(contigs.size() == 1u && contigs[0]);
                    CHECK(got.aux_allreduces == 1u && got.swa_allreduces == 1u);
                    CHECK(ref.aux_allreduces == s && ref.swa_allreduces == s);
                    CHECK(got.weight_gemm_calls == 6u && ref.weight_gemm_calls == 6u * s);
                    CHECK(got.record_consumed_calls == (mapped ? 2u : 0u));
                }
            }
        }
    }
}

void test_gapped_spec_verify_and_uneven_runs() {
    // S = 8 spec_verify with rejected draft rows leaving gaps between committed prefixes!
    const std::array<uint32_t, 8> allocated{{5u, 9u, 5u, 9u, 6u, 5u, 9u, 5u}};
    const std::array<uint32_t, 8> valid{{1u, 4u, 5u, 2u, 6u, 3u, 9u, 1u}};
    uint32_t cursor = 0u;
    std::vector<SimReq> reqs;
    for (uint32_t i = 0; i < 8u; ++i) {
        reqs.push_back({i + 2u, cursor, valid[i], true, {}});
        cursor += allocated[i];
    }
    for (bool mapped : {false, true}) {
        SimState ref = make_sim_state(cursor, 128u, 777u);
        SimState got = ref;
        for (const auto &r : reqs) sim_run_single(ref, r, mapped);
        size_t chunks = 0u;
        std::vector<bool> contigs;
        CHECK(sim_run_batch(got, reqs, 128u, mapped, &chunks, &contigs));
        CHECK(states_equal(ref, got));
        CHECK(chunks == 1u && contigs.size() == 1u && !contigs[0]);
        CHECK(ref.aux_allreduces == 8u && ref.swa_allreduces == 8u);
        CHECK(got.aux_allreduces == 1u && got.swa_allreduces == 1u);
        CHECK(got.weight_gemm_calls == 6u);
        CHECK(got.record_consumed_calls == (mapped ? 2u : 0u));
    }
}

void test_window_clamping_and_mixed_decode_prefill() {
    // Mixed: decode S=0 (5 rows, gap after), prefill S=1 (220 rows -> clamped to tail 128),
    // decode S=2 (1 row), prefill S=3 (300 rows, two captures at pos+128 and pos+256),
    // prefill S=4 (128 rows, capture coinciding with final row -> tail_n == 0!),
    // skipped/empty request count=0 (must be ignored cleanly).
    const uint32_t total = 9u + 220u + 1u + 300u + 128u;
    SimState ref = make_sim_state(total, 128u, 2026u);
    SimState got = ref;
    const uint32_t f0 = 0u, f1 = 9u, f2 = f1 + 220u, f3 = f2 + 1u, f4 = f3 + 300u;
    std::vector<SimReq> reqs = {
        {0u, f0, 5u, true, {}},
        {1u, f1, 220u, false, {}},
        {2u, f2, 1u, true, {}},
        {3u, f3, 300u, false,
         {{ref.row_pos[f3] - 5u, 1u}, // ignored: end <= start
          {ref.row_pos[f3] + 128u, 3u},
          {ref.row_pos[f3] + 256u, 4u},
          {ref.row_pos[f3] + 400u, 5u}}}, // ignored: end > start + count
        {4u, f4, 128u, false, {{ref.row_pos[f4] + 128u, 6u}}},
        {5u, f4, 0u, false, {}},
    };
    // Make row_pos strictly contiguous per request so capture math matches engine invariants.
    for (const auto &r : reqs) {
        for (uint32_t k = 0; k < r.count; ++k) {
            ref.row_pos[r.first + k] = 100u * (r.seq_slot + 1u) + k;
            got.row_pos[r.first + k] = 100u * (r.seq_slot + 1u) + k;
        }
    }
    reqs[3].captures = {{ref.row_pos[f3] - 1u, 1u},
                        {ref.row_pos[f3] + 128u, 3u},
                        {ref.row_pos[f3] + 256u, 4u},
                        {ref.row_pos[f3] + 301u, 5u}};
    reqs[4].captures = {{ref.row_pos[f4] + 128u, 6u}};

    for (const auto &r : reqs) sim_run_single(ref, r, true);
    size_t chunks = 0u;
    CHECK(sim_run_batch(got, reqs, 128u, true, &chunks));
    CHECK(states_equal(ref, got));
    // Windows: 5 + 128 + 1 + 128 + 128 + 44 + 128 = 562 rows -> multiple chunks <= 128.
    CHECK(chunks >= 5u && got.max_rows_seen <= 128u);
    CHECK(got.aux_allreduces == chunks && got.swa_allreduces == chunks);
    CHECK(got.record_consumed_calls == 2u * chunks);
}

void test_chunk_splitting_and_same_slot_yoco_frames() {
    // Same SeqState with two consecutive YOCO frames (wrap-around pos % 128!), plus
    // tight max_chunk_rows forcing BOTH inter-window and intra-window splitting!
    const uint32_t total = 260u;
    for (uint32_t cap : {1u, 7u, 37u, 100u, 128u}) {
        SimState ref = make_sim_state(total, cap, 9001u + cap);
        SimState got = ref;
        for (uint32_t k = 0; k < total; ++k) {
            ref.row_pos[k] = k;
            got.row_pos[k] = k;
        }
        std::vector<SimReq> reqs = {
            {7u, 0u, 140u, false, {{128u, 9u}}},
            {7u, 160u, 100u, false, {{260u, 10u}}},
        };
        for (const auto &r : reqs) sim_run_single(ref, r, true);
        size_t chunks = 0u;
        CHECK(sim_run_batch(got, reqs, cap, true, &chunks));
        CHECK(states_equal(ref, got));
        CHECK(got.max_rows_seen <= cap);
        CHECK(chunks >= 2u);
        CHECK(got.record_consumed_calls == 2u * chunks);
    }
}

void test_adversarial_plan_errors() {
    // Non-increasing capture end must fail cleanly (no unsigned wraparound!).
    {
        const std::array<CaptureEntry, 2> bad_caps{{{10u, 1u}, {10u, 2u}}};
        const std::array<SaveRequestDesc, 1> reqs{{{0u, 0u, 20u, bad_caps}}};
        SaveWindowPlanStorage<kMaxSaveWindows> plan{};
        CHECK(plan_save_windows(reqs, 128u, plan) == PlanStatus::InvalidCaptureOrder);
    }
    // Zero window_size rejected.
    {
        const std::array<SaveRequestDesc, 1> reqs{{{0u, 0u, 5u, {}}}};
        SaveWindowPlanStorage<kMaxSaveWindows> plan{};
        CHECK(plan_save_windows(reqs, 0u, plan) == PlanStatus::InvalidWindow);
    }
    // Row offset overflow rejected.
    {
        const std::array<SaveRequestDesc, 1> reqs{
            {{0u, std::numeric_limits<uint32_t>::max() - 2u, 10u, {}}}};
        SaveWindowPlanStorage<kMaxSaveWindows> plan{};
        CHECK(plan_save_windows(reqs, 128u, plan) == PlanStatus::Overflow);
    }
    // Plan capacity overflow rejected (never silent truncation!).
    {
        std::array<SaveRequestDesc, 4> reqs{};
        for (uint32_t i = 0; i < 4u; ++i) reqs[i] = {i * 10u, i * 4u, 4u, {}};
        SaveWindowPlanStorage<2u> tiny{};
        CHECK(plan_save_windows(reqs, 128u, tiny) == PlanStatus::Overflow);
    }
    // next_chunk with max_chunk_rows == 0 returns false safely.
    {
        const std::array<SaveRequestDesc, 1> reqs{{{0u, 0u, 4u, {}}}};
        SaveWindowPlanStorage<kMaxSaveWindows> plan{};
        CHECK(plan_save_windows(reqs, 128u, plan) == PlanStatus::Ok);
        ChunkCursor cur{};
        ChunkPlan chunk{};
        CHECK(!next_chunk(plan, 0u, cur, chunk));
    }
}

void test_swa_slice_offset_math() {
    // Verify swa_slice_elem_offset matches [stage][total_n][kv_dim] layout.
    CHECK(swa_slice_elem_offset(0u, 40u, 0u, 512u) == 0u);
    CHECK(swa_slice_elem_offset(0u, 40u, 5u, 512u) == 2560u);
    CHECK(swa_slice_elem_offset(1u, 40u, 5u, 512u) == 45u * 512u);
    CHECK(swa_slice_elem_offset(2u, 40u, 35u, 512u) == 115u * 512u);
    CHECK(swa_slice_elem_offset(2u, 128u, 127u, 512u) == 383u * 512u);
}

} // namespace

int main() {
    test_env_parser();
    test_workspace_limits();
    test_swa_slice_offset_math();
    test_empty_and_s1_to_s8_exactness();
    test_gapped_spec_verify_and_uneven_runs();
    test_window_clamping_and_mixed_decode_prefill();
    test_chunk_splitting_and_same_slot_yoco_frames();
    test_adversarial_plan_errors();
    std::printf("test_dspine2_save_batch: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
