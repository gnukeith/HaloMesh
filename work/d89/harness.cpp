// CPU-only counterexample harness for the c05r2 layer-20 wire-block change.
// Includes patched production forward.cpp + schedule.cpp/dist_index.hpp.
#include "scratch/kernels/runtime/src/forward.cpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSentinel = 0xdeadbeefu;
constexpr uint32_t kTestMaxRows = 5111u; // exercises 2 dead chunks with an empty rank tail

struct ThreadCtx {
    uint32_t *topk_base = nullptr;
    uint32_t *cand_base = nullptr;
    const hmrt::StepPlan *plan = nullptr;
    int rank = -1;
    bool corrupt_token = false;
    int corrupt_token_row = -1;
    bool corrupt_block = false;
    int corrupt_block_row = -1;
    std::vector<uint32_t> *compact_reads = nullptr;
};

thread_local ThreadCtx *tl_ctx = nullptr;
thread_local int tl_rank = -1;

struct GatherRec {
    size_t offsets[3]{};
    size_t bytes[3]{};
    size_t total() const { return bytes[0] + bytes[1] + bytes[2]; }
};
size_t transcript_total(const std::vector<GatherRec> &t) {
    size_t n = 0;
    for (const auto &r : t) n += r.total();
    return n;
}

struct GatherState {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t epoch = 1;
    size_t offsets[3]{};
    size_t bytes[3]{};
    uint8_t *bufs[3]{};
    bool mismatch = false;
    std::vector<GatherRec> transcript;
};

GatherState g_gather;
std::atomic<uint64_t> g_identity_calls{0};

void fail(const char *what) {
    std::fprintf(stderr, "FALSIFIER: %s\n", what);
    std::fflush(stderr);
    std::exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail(msg); } while (0)

void fill_valid_tokens(uint32_t *tok, uint32_t row_idx, uint32_t len) {
    if (len >= hmrt::kIndexTopK) {
        const uint32_t base = row_idx % (len - hmrt::kIndexTopK + 1u);
        for (uint32_t j = 0; j < hmrt::kIndexTopK; ++j) tok[j] = base + j;
    } else {
        for (uint32_t j = 0; j < hmrt::kIndexTopK; ++j)
            tok[j] = j < len ? j : static_cast<uint32_t>(UINT32_MAX);
    }
}

void fill_valid_blocks(uint32_t *blk, uint32_t row_idx, uint32_t len) {
    const uint32_t nb = (len + 7u) / 8u;
    const uint32_t pad = static_cast<uint32_t>(UINT32_MAX);
    if (nb <= 2048u) {
        for (uint32_t j = 0; j < 2048u; ++j) blk[j] = j < nb ? j : pad;
    } else {
        const uint32_t range = nb - 2047u;
        const uint32_t base = row_idx % range;
        for (uint32_t j = 0; j < 2047u; ++j) blk[j] = base + j;
        blk[2047] = nb - 1u;
    }
}

} // namespace

extern "C" {

size_t hm_select_scratch_bytes(uint32_t m, uint32_t n, int) {
    if (!m || !n) return 0;
    return 4096u;
}

hm_status_t hm_index_iu8(hm_context, hm_index ip) {
    if (tl_ctx && ip.candidate_ids && tl_ctx->cand_base && tl_ctx->compact_reads) {
        const ptrdiff_t diff = ip.candidate_ids - tl_ctx->cand_base;
        if (diff < 0 || (diff % static_cast<ptrdiff_t>(hmrt::kCandidateBlocks)) != 0)
            return HM_INVALID_ARGUMENT;
        const uint32_t start =
            static_cast<uint32_t>(diff / static_cast<ptrdiff_t>(hmrt::kCandidateBlocks));
        for (uint32_t i = 0; i < ip.m; ++i) tl_ctx->compact_reads->push_back(start + i);
    }
    return HM_OK;
}

hm_status_t hm_select_tiled(hm_context, hm_selection sel) {
    if (sel.m && !sel.positions) return HM_INVALID_ARGUMENT;
    return HM_OK;
}

hm_status_t hm_index_iu8_with_maxima(hm_context, hm_index ip, uint32_t *) {
    if (ip.candidate_ids) return HM_INVALID_ARGUMENT;
    return HM_OK;
}

hm_status_t hm_select_tiled_with_maxima(hm_context, hm_selection sel, const uint32_t *) {
    if (!tl_ctx || !tl_ctx->topk_base || !tl_ctx->cand_base || !tl_ctx->plan)
        return HM_INVALID_ARGUMENT;
    if (!sel.positions || !sel.block_ids) return HM_INVALID_ARGUMENT;
    const ptrdiff_t diff = reinterpret_cast<const uint32_t *>(sel.positions) - tl_ctx->topk_base;
    if (diff < 0 || (diff % hmrt::kIndexTopK) != 0) return HM_INVALID_ARGUMENT;
    const uint32_t start_step = static_cast<uint32_t>(diff / hmrt::kIndexTopK);
    for (uint32_t i = 0; i < sel.m; ++i) {
        const uint32_t row = start_step + i;
        if (row >= tl_ctx->plan->rows.size()) return HM_INVALID_ARGUMENT;
        const uint32_t len = tl_ctx->plan->rows[row].abs_pos + 1u; // layer 20 cr=1
        uint32_t *tok = reinterpret_cast<uint32_t *>(sel.positions) + size_t(i) * hmrt::kIndexTopK;
        uint32_t *blk = sel.block_ids + size_t(i) * hmrt::kCandidateBlocks;
        fill_valid_tokens(tok, row, len);
        fill_valid_blocks(blk, row, len);
        if (tl_ctx->corrupt_token && int(row) == tl_ctx->corrupt_token_row) {
            tok[1] = tok[0];
        }
        if (tl_ctx->corrupt_block && int(row) == tl_ctx->corrupt_block_row) {
            blk[0] = static_cast<uint32_t>(UINT32_MAX);
        }
    }
    return HM_OK;
}

} // extern "C"

hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind, hipStream_t) {
    if (!bytes) return hipSuccess;
    if (!dst || !src) return hipErrorInvalidValue;
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}

hipError_t hipMemsetAsync(void *dst, int v, size_t bytes, hipStream_t) {
    if (bytes && dst) std::memset(dst, v, bytes);
    return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int) { return hipSuccess; }

namespace hmrt {

hm_engine_status_t allgather_index_chunk(Engine &, const size_t offsets[HM_RDMA_WORLD_SIZE],
                                         const size_t bytes[HM_RDMA_WORLD_SIZE], uint8_t *wire_buf) {
    GatherState &gs = g_gather;
    std::unique_lock<std::mutex> lk(gs.mu);
    const int r = tl_rank;
    if (r < 0 || r >= 3) {
        gs.mismatch = true;
        return HM_ENGINE_E_PROTOCOL;
    }
    if (gs.arrived == 0) {
        for (int i = 0; i < 3; ++i) {
            gs.offsets[i] = offsets[i];
            gs.bytes[i] = bytes[i];
        }
    } else {
        for (int i = 0; i < 3; ++i) {
            if (gs.offsets[i] != offsets[i] || gs.bytes[i] != bytes[i]) gs.mismatch = true;
        }
    }
    gs.bufs[r] = wire_buf;
    ++gs.arrived;
    const uint64_t my_epoch = gs.epoch;
    if (gs.arrived == 3) {
        GatherRec rec{};
        for (int i = 0; i < 3; ++i) {
            rec.offsets[i] = gs.offsets[i];
            rec.bytes[i] = gs.bytes[i];
        }
        gs.transcript.push_back(rec);
        if (!gs.mismatch) {
            for (int d = 0; d < 3; ++d) {
                if (!gs.bufs[d]) { gs.mismatch = true; break; }
                for (int s = 0; s < 3; ++s) {
                    if (gs.bytes[s])
                        std::memcpy(gs.bufs[d] + gs.offsets[s], gs.bufs[s] + gs.offsets[s],
                                    gs.bytes[s]);
                }
            }
        }
        gs.arrived = 0;
        ++gs.epoch;
        gs.cv.notify_all();
        const bool bad = gs.mismatch;
        lk.unlock();
        return bad ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
    }
    gs.cv.wait(lk, [&] { return gs.epoch != my_epoch; });
    const bool bad = gs.mismatch;
    lk.unlock();
    return bad ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
}

namespace ops {
void table_fill_rows(uint32_t *, const uint32_t *, uint32_t, uint32_t, unsigned) {}
void multi_tables(Engine &, const AttentionBatch *, unsigned, unsigned, unsigned, bool, bool) {}
void fill_identity_topk(const uint32_t *, uint32_t, uint32_t, uint32_t *, uint32_t *) {
    ++g_identity_calls;
}
} // namespace ops

} // namespace hmrt

namespace {

hmrt::StepPlan make_plan(uint32_t p0, uint32_t rows, uint32_t total_prompt, uint32_t late_flags,
                         const std::vector<uint32_t> &emit_rows, uint32_t kind = 1,
                         uint32_t spec_verify = 0, uint32_t n_image_rows = 0,
                         uint32_t slots = 1, bool nonzero_row_kind = false) {
    hmrt::StepPlan plan;
    plan.spec_verify = spec_verify;
    plan.n_image_rows = n_image_rows;
    plan.slots.resize(slots);
    for (uint32_t s = 0; s < slots; ++s) {
        auto &sm = plan.slots[s];
        sm.seq_id = s + 1;
        sm.kind = static_cast<uint8_t>(kind);
        sm.pos = p0;
        sm.token_count = s ? 0 : rows;
        sm.total_prompt_tokens = total_prompt;
        sm.late_flags = late_flags;
    }
    plan.rows.resize(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        auto &rp = plan.rows[i];
        rp.seq_id = 1;
        rp.abs_pos = p0 + i;
        rp.token_id = i;
        rp.kind = nonzero_row_kind && i == 0 ? 1u : 0u;
        rp.slot_index = 0;
        rp.flags = 0;
    }
    for (uint32_t e : emit_rows) {
        if (e < rows) plan.rows[e].flags |= 2u;
    }
    return plan;
}

hmrt::PrefixCuts make_cuts(std::initializer_list<uint32_t> vals) {
    hmrt::PrefixCuts cuts{};
    size_t i = 0;
    for (uint32_t v : vals) {
        if (i < cuts.size()) cuts[i++] = v;
    }
    return cuts;
}

// ---------------------------------------------------------------------------
// 1. Model checks: begin monotonicity, late_dead vs production spans/consumers,
//    interval/subwindow invariance.

void test_model() {
    using namespace hmrt;
    // begin(layer,E) must shrink as layer rises, and layer-24 cone must contain
    // every later compact layer cone for all E up to context max.
    for (uint32_t E = 0; E <= 1048576u; E += (E < 200000u ? 1u : 17u)) {
        const uint32_t b24 = YocoPlan::begin(24, E);
        const uint32_t b28 = YocoPlan::begin(28, E);
        const uint32_t b32 = YocoPlan::begin(32, E);
        const uint32_t b36 = YocoPlan::begin(36, E);
        CHECK(b24 <= b28 && b28 <= b32 && b32 <= b36 && b36 <= E,
              "YocoPlan::begin cone containment failed");
    }
    uint64_t combos = 0, rows_checked = 0, intervals_checked = 0, partition_checks = 0;
    const uint32_t p0_choices[] = {0u, 12345u, 32768u};
    const uint32_t rows_choices[] = {1u, 3u, 4u, 128u, 129u, 512u, 1024u, 2048u, 4096u};
    const uint32_t emit_modes = 4; // none, first, mid, last
    const uint32_t cut_modes = 3;  // none, one, two
    for (uint32_t p0 : p0_choices) {
        for (uint32_t rows : rows_choices) {
            for (uint32_t tdelta : {uint32_t(0), uint32_t(4096)}) {
                const uint32_t total = p0 + rows + tdelta;
                for (uint32_t pref_mode = 0; pref_mode < 3; ++pref_mode) {
                    uint32_t prefix = 0;
                    if (pref_mode == 1) prefix = p0 + 1;
                    if (pref_mode == 2) prefix = p0 + rows / 2;
                    for (uint32_t emit_mode = 0; emit_mode < emit_modes; ++emit_mode) {
                        std::vector<uint32_t> emits;
                        if (emit_mode == 1) emits.push_back(0);
                        if (emit_mode == 2) emits.push_back(rows / 2);
                        if (emit_mode == 3) emits.push_back(rows - 1);
                        for (uint32_t cut_mode = 0; cut_mode < cut_modes; ++cut_mode) {
                            PrefixCuts cuts{};
                            if (cut_mode >= 1) cuts[0] = p0 + rows / 3;
                            if (cut_mode >= 2) cuts[1] = p0 + (2 * rows) / 3;
                            const StepPlan plan =
                                make_plan(p0, rows, total, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                          emits);
                            const YocoPlan yoco(plan, p0, prefix, true, cuts);
                            ++combos;
                            if (!yoco.active()) {
                                CHECK(!yoco.late_dead(0, rows) && !yoco.late_dead(0, 1),
                                      "inactive yoco reported dead");
                                continue;
                            }
                            std::vector<uint8_t> consumed(rows, 0);
                            std::vector<std::array<uint8_t, 4>> consumed_layer(rows);
                            const unsigned test_layers[4] = {24u, 28u, 32u, 36u};
                            for (unsigned li = 0; li < 4; ++li) {
                                const auto spans = yoco.spans(test_layers[li], 0, rows);
                                for (const auto &sp : spans) {
                                    CHECK(sp.count > 0 && sp.first + sp.count <= rows,
                                          "span outside step");
                                    if (!sp.kv_only) {
                                        for (uint32_t r = sp.first; r < sp.first + sp.count; ++r) {
                                            consumed[r] = 1;
                                            consumed_layer[r][li] = 1;
                                        }
                                    }
                                }
                            }
                            std::vector<uint8_t> row_dead(rows);
                            for (uint32_t r = 0; r < rows; ++r) {
                                const bool dead1 = yoco.late_dead(r, 1);
                                row_dead[r] = dead1 ? 1 : 0;
                                ++rows_checked;
                                // Any row handed to compact index_queries must keep blocks.
                                CHECK(!(dead1 && consumed[r]),
                                      "late_dead true for a compact-layer indexed row");
                                // Expected exactness: layer-24 cone == consumed set.
                                CHECK(dead1 != (consumed[r] != 0),
                                      "late_dead disagrees with compact-layer span set");
                                // Layer 24 must cover every later compact reader.
                                if (consumed_layer[r][1] || consumed_layer[r][2] ||
                                    consumed_layer[r][3])
                                    CHECK(consumed_layer[r][0] != 0,
                                          "later compact layer read outside layer-24 span");
                            }
                            // Interval property: late_dead(a,b) == all rows in [a,b) dead.
                            const uint32_t cut = rows >= 2 ? PrefillSchedule{rows, 2u}.begin(1u) : 0;
                            std::vector<std::pair<uint32_t, uint32_t>> wins;
                            wins.push_back({0, rows});
                            if (cut && cut < rows) {
                                wins.push_back({0, cut});
                                wins.push_back({cut, rows - cut});
                            }
                            for (uint32_t w = 1; w <= rows; w += std::max(1u, rows / 17u)) {
                                wins.push_back({0, w});
                                wins.push_back({rows - w, w});
                            }
                            if (rows > 4) {
                                wins.push_back({1, rows - 1});
                                wins.push_back({rows / 2, rows - rows / 2});
                                wins.push_back({0, rows / 2});
                                wins.push_back({rows / 2, rows / 2});
                            }
                            for (auto [a, b] : wins) {
                                if (!b || a >= rows || a + b > rows) continue;
                                const bool d = yoco.late_dead(a, b);
                                bool all_dead = true;
                                for (uint32_t r = a; r < a + b; ++r)
                                    all_dead &= row_dead[r] != 0;
                                CHECK(d == all_dead, "interval late_dead disagrees with rows");
                                ++intervals_checked;
                            }
                            // Subwindow partition of spans must equal whole-step spans per layer.
                            auto collect = [&](unsigned layer, std::vector<uint32_t> bounds) {
                                std::vector<std::array<uint8_t, 2>> out(rows); // [kv_only, full]
                                bounds.push_back(rows);
                                for (size_t bi = 0; bi + 1 < bounds.size(); ++bi) {
                                    uint32_t start = bounds[bi], count = bounds[bi + 1] - bounds[bi];
                                    for (const auto &sp : yoco.spans(layer, start, count)) {
                                        for (uint32_t r = sp.first; r < sp.first + sp.count; ++r) {
                                            CHECK(r < rows, "partition span out of range");
                                            out[r][sp.kv_only ? 0 : 1] = 1;
                                        }
                                    }
                                }
                                return out;
                            };
                            std::vector<std::vector<uint32_t>> partitions;
                            partitions.push_back({0});
                            if (cut && cut < rows) partitions.push_back({0, cut});
                            if (rows >= 256) partitions.push_back({0, rows / 4, rows / 2, (3 * rows) / 4});
                            for (const auto &part : partitions) {
                                for (unsigned layer : test_layers) {
                                    std::vector<uint32_t> bounds = part;
                                    std::vector<uint32_t> whole = {0};
                                    auto a = collect(layer, whole);
                                    auto b = collect(layer, bounds);
                                    CHECK(a == b, "subwindow spans differ from whole-step spans");
                                    ++partition_checks;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Inactive construction cases: every branch of YocoPlan must disable wire change.
    {
        const PrefixCuts cuts{};
        auto inactive = [&](const StepPlan &plan, uint32_t p0, bool enabled) {
            const YocoPlan y(plan, p0, 0, enabled, cuts);
            CHECK(!y.active(), "expected inactive yoco");
            CHECK(!y.late_dead(0, 1) && !y.late_dead(0, 4096) && !y.late_dead(100, 0),
                  "inactive yoco late_dead must be false");
        };
        StepPlan good = make_plan(32768, 512, 54528, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {});
        inactive(good, 32768, false);
        inactive(make_plan(32768, 512, 54528, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 1, 0, 0, 2),
                 32768, true);
        inactive(make_plan(32768, 512, 54528, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 1, 1),
                 32768, true);
        inactive(make_plan(32768, 512, 54528, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 1, 0, 1),
                 32768, true);
        inactive(make_plan(32768, 512, 54528, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 0),
                 32768, true);
        inactive(make_plan(32768, 512, 0, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}), 32768, true);
        inactive(make_plan(32768, 512, 54528, 0, {}), 32768, true);
        inactive(make_plan(32768, 512, 54528, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 1, 0, 0,
                           1, true),
                 32768, true);
        CHECK(!YocoPlan(good, 32768, 0, true, cuts).late_dead(0, 0),
              "count=0 must stay live/conservative");
        // Not enough emit endpoints to overflow: 7 cuts + total + prefix + emit = capacity.
        PrefixCuts full{};
        for (size_t i = 0; i < full.size(); ++i) full[i] = 32769u + uint32_t(i * 64);
        const YocoPlan y(good, 32768, 32768 + 128, true, full);
        CHECK(y.active(), "capacity boundary yoco should stay active");
        CHECK(!y.late_dead(0, 1), "capacity boundary yoco lost cone");
    }
    std::printf("[model] PASS combos=%llu rows=%llu intervals=%llu partitions=%llu\n",
                (unsigned long long)combos, (unsigned long long)rows_checked,
                (unsigned long long)intervals_checked, (unsigned long long)partition_checks);
}

// ---------------------------------------------------------------------------
// 2. dist_index header contract tests.

void test_dist_idx() {
    using namespace hmrt::dist_idx;
    CHECK(kBlockStageRows >= per_rank_cap(true), "stage rows < live cap");
    CHECK(size_t(kBlockStageRows) * kTopBlocks <= kPeerSlotWords, "stage slot overflow");
    CHECK(kWorldSize == 3u, "world size");
    // Stage slice bounds for every possible owned row count under tokens-only cap.
    for (uint32_t n = 0; n <= per_rank_cap(false); ++n) {
        uint32_t done = 0;
        while (done < n) {
            const uint32_t m = std::min(kBlockStageRows, n - done);
            const size_t stage_words = size_t(m) * kTopBlocks;
            CHECK(size_t(kPeerSlotWords) + stage_words <= kHostScratchWords,
                  "dead block stage exceeds dist_idx_buf");
            CHECK(size_t(n) * kTopTokens <= kPeerSlotWords, "token copy exceeds slot");
            done += m;
        }
    }
    // Chunk layout over critical counts and both wire modes.
    const uint32_t counts[] = {0u,    1u,    2u,    3u,    4u,    5u,    341u,  342u,
                               512u,  1023u, 1024u, 1703u, 1704u, 2048u, 3406u, 4096u,
                               5109u, 5110u, 5111u, 8192u, 8193u};
    uint64_t chunks_checked = 0;
    for (uint32_t count : counts) {
        for (bool cand : {false, true}) {
            const uint32_t nc = chunk_count(count, cand);
            if (!count || count > kMaxBatchRows) {
                CHECK(nc == 0, "chunk_count bad zero/overflow");
                ChunkPlan bad{};
                CHECK(!build_chunk_plan(count, cand, 0, hmrt::kGatherBytes, bad),
                      "build_chunk_plan accepted invalid count");
                continue;
            }
            CHECK(nc >= 1, "chunk_count zero for valid count");
            uint32_t covered[kWorldSize] = {};
            for (uint32_t c = 0; c < nc; ++c) {
                ChunkPlan cp{};
                CHECK(build_chunk_plan(count, cand, c, hmrt::kGatherBytes, cp), "build_chunk_plan failed");
                CHECK(cp.total_bytes <= hmrt::kGatherBytes, "chunk total exceeds wire cap");
                CHECK(cp.total_bytes <= kDefaultWireCapBytes, "chunk exceeds default cap");
                size_t cursor = 0;
                for (uint32_t r = 0; r < kWorldSize; ++r) {
                    CHECK(cp.byte_offsets[r] == cursor, "offset not contiguous");
                    CHECK((cp.byte_offsets[r] % 4u) == 0, "offset unaligned");
                    const uint32_t b0 = boundary(count, r), b1 = boundary(count, r + 1);
                    const uint32_t owned = b1 - b0;
                    const uint32_t off_rows = c * per_rank_cap(cand);
                    const uint32_t lo = off_rows < owned ? b0 + off_rows : b1;
                    const uint32_t hi = off_rows + per_rank_cap(cand) < owned
                                            ? b0 + off_rows + per_rank_cap(cand)
                                            : b1;
                    CHECK(cp.row_lo[r] == lo && cp.row_hi[r] == hi, "row bounds mismatch");
                    CHECK(cp.row_count[r] == hi - lo, "row count mismatch");
                    covered[r] += cp.row_count[r];
                    const size_t expected =
                        cp.row_count[r] ? size_t(cp.row_count[r]) * stride_bytes(cand) : 4u;
                    CHECK(cp.byte_lengths[r] == expected, "byte length mismatch");
                    if (cp.row_count[r])
                        CHECK(cp.byte_lengths[r] <= size_t(per_rank_cap(cand)) * stride_bytes(cand),
                              "slice exceeds per-rank cap");
                    cursor += cp.byte_lengths[r];
                }
                CHECK(cursor == cp.total_bytes, "cursor mismatch");
                ++chunks_checked;
            }
            for (uint32_t r = 0; r < kWorldSize; ++r)
                CHECK(covered[r] == boundary(count, r + 1) - boundary(count, r),
                      "chunk rows not exactly partitioned");
            // Empty-slice behavior must still send a 4-byte status word.
            if (cand && (count == 1024u || count == 2048u)) {
                bool saw_empty = false;
                for (uint32_t c = 0; c < nc; ++c) {
                    ChunkPlan cp{};
                    CHECK(build_chunk_plan(count, cand, c, hmrt::kGatherBytes, cp), "plan");
                    for (uint32_t r = 0; r < kWorldSize; ++r)
                        if (!cp.row_count[r]) {
                            CHECK(cp.byte_lengths[r] == 4u, "empty slice must send status word");
                            saw_empty = true;
                        }
                }
                CHECK(saw_empty, "expected an empty slice in live multi-chunk");
            }
            if (!cand && (count == 5110u || count == 5111u)) {
                bool saw_empty = false;
                for (uint32_t c = 0; c < nc; ++c) {
                    ChunkPlan cp{};
                    CHECK(build_chunk_plan(count, cand, c, hmrt::kGatherBytes, cp), "plan");
                    for (uint32_t r = 0; r < kWorldSize; ++r)
                        if (!cp.row_count[r]) {
                            CHECK(cp.byte_lengths[r] == 4u, "empty dead slice status word");
                            saw_empty = true;
                        }
                }
                CHECK(saw_empty, "expected empty slice in dead multi-chunk");
            }
        }
        if (count && count <= kMaxBatchRows) {
            const ChunkPlan *unused = nullptr;
            (void)unused;
        }
    }
    // validate_block_list exactness vs an independent copy of the old predicate.
    auto independent_validate = [](const uint32_t *blocks, uint32_t len) {
        const uint32_t n_blocks = (len + 7u) / 8u;
        if (!validate_id_list(blocks, kTopBlocks, n_blocks)) return false;
        return !len || blocks[std::min(kTopBlocks, n_blocks) - 1u] == (len - 1u) / 8u;
    };
    const uint32_t lens[] = {0u, 1u, 7u, 8u, 9u, 100u, 16383u, 16384u, 16385u, 32768u,
                             1048576u};
    uint64_t block_lists = 0;
    for (uint32_t len : lens) {
        std::vector<uint32_t> blk(kTopBlocks);
        fill_valid_blocks(blk.data(), 3, len);
        CHECK(validate_block_list(blk.data(), len), "valid block list rejected");
        CHECK(independent_validate(blk.data(), len), "independent rejected valid list");
        ++block_lists;
        // Corrupt first entry, order, padding, newest pin.
        {
            auto c = blk;
            c[0] = len == 0 ? 0u : static_cast<uint32_t>(UINT32_MAX);
            CHECK(!validate_block_list(c.data(), len), "corrupt block0 accepted");
        }
        if (len > 0) {
            auto c = blk;
            const uint32_t n_blocks = (len + 7u) / 8u;
            const uint32_t pin = std::min(kTopBlocks, n_blocks) - 1u;
            c[pin] = c[pin] ? c[pin] - 1u : 1u;
            CHECK(!validate_block_list(c.data(), len), "bad newest pin accepted");
            auto d = blk;
            if (pin >= 1) std::swap(d[pin - 1], d[pin]);
            // Swapping may still be ascending only if equal (never in valid list).
            if (n_blocks > 1) CHECK(!validate_block_list(d.data(), len), "bad order accepted");
        }
        if (len < 16384u && len > 0) {
            auto c = blk;
            const uint32_t n_blocks = (len + 7u) / 8u;
            if (n_blocks < kTopBlocks) {
                c[n_blocks] = 0;
                CHECK(!validate_block_list(c.data(), len), "bad padding accepted");
            }
        }
        ++block_lists;
    }
    // Status/token/block roundtrip across chunks with empty tail slices.
    for (bool cand : {false, true}) {
        const uint32_t count = 1024u;
        const uint32_t nc = chunk_count(count, cand);
        const uint32_t cap = per_rank_cap(cand);
        std::vector<uint32_t> tokens(size_t(count) * kTopTokens);
        for (uint32_t i = 0; i < count; ++i)
            fill_valid_tokens(&tokens[size_t(i) * kTopTokens], i, 32768u + i);
        for (uint32_t status_rank = 0; status_rank < 4; ++status_rank) {
            std::vector<std::vector<uint8_t>> rank_bufs(kWorldSize);
            for (uint32_t r = 0; r < kWorldSize; ++r) rank_bufs[r].assign(hmrt::kGatherBytes, 0);
            for (uint32_t c = 0; c < nc; ++c) {
                ChunkPlan cp{};
                CHECK(build_chunk_plan(count, cand, c, hmrt::kGatherBytes, cp), "plan");
                for (uint32_t r = 0; r < kWorldSize; ++r) {
                    const uint32_t cnt = cp.row_count[r];
                    const uint32_t st = (int(r) == int(status_rank)) ? kStatusBadPage : 0u;
                    std::vector<uint32_t> blocks(size_t(cnt) * kTopBlocks);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const uint32_t row = cp.row_lo[r] + i;
                        CHECK(row < count, "row out of range");
                        fill_valid_blocks(&blocks[size_t(i) * kTopBlocks], row, 32768u + row);
                    }
                    CHECK(pack_frame(cand, st, cnt,
                                     cnt ? &tokens[size_t(cp.row_lo[r]) * kTopTokens] : nullptr,
                                     (cnt && cand) ? blocks.data() : nullptr,
                                     reinterpret_cast<uint32_t *>(rank_bufs[r].data() + cp.byte_offsets[r]),
                                     cp.byte_lengths[r] / 4u),
                          "pack_frame failed");
                }
                for (uint32_t local = 0; local < kWorldSize; ++local) {
                    std::vector<uint8_t> gathered(hmrt::kGatherBytes, 0);
                    for (uint32_t r = 0; r < kWorldSize; ++r)
                        std::memcpy(gathered.data() + cp.byte_offsets[r],
                                    rank_bufs[r].data() + cp.byte_offsets[r], cp.byte_lengths[r]);
                    PeerOut peers[2]{};
                    std::vector<uint32_t> ptok[2], pblk[2];
                    for (uint32_t p = 0; p < 2; ++p) {
                        const uint32_t peer = p < local ? p : p + 1;
                        const uint32_t pmax = std::max(1u, cp.row_count[peer]);
                        ptok[p].assign(size_t(pmax) * kTopTokens, 0);
                        pblk[p].assign(size_t(pmax) * kTopBlocks, 0);
                        peers[p].tokens = ptok[p].data();
                        peers[p].blocks = cand ? pblk[p].data() : nullptr;
                    }
                    uint32_t lens[kMaxBatchRows]{};
                    for (uint32_t i = 0; i < count; ++i) lens[i] = 32768u + i;
                    const uint32_t gstat = validate_chunk_frames(cand, local, lens, cp,
                                                                 gathered.data(), hmrt::kGatherBytes, peers);
                    if (status_rank < kWorldSize) {
                        CHECK(gstat == kStatusBadPage, "status (row or empty tail) not propagated");
                        continue;
                    }
                    CHECK(gstat == 0u, "clean frames rejected");
                    for (uint32_t p = 0; p < 2; ++p) {
                        const uint32_t peer = p < local ? p : p + 1;
                        for (uint32_t i = 0; i < cp.row_count[peer]; ++i) {
                            const uint32_t row = cp.row_lo[peer] + i;
                            CHECK(std::equal(&peers[p].tokens[size_t(i) * kTopTokens],
                                             &peers[p].tokens[size_t(i + 1) * kTopTokens],
                                             &tokens[size_t(row) * kTopTokens]),
                                  "peer token copy mismatch");
                            if (cand) {
                                std::vector<uint32_t> expected(kTopBlocks);
                                fill_valid_blocks(expected.data(), row, 32768u + row);
                                CHECK(std::equal(&peers[p].blocks[size_t(i) * kTopBlocks],
                                                 &peers[p].blocks[size_t(i + 1) * kTopBlocks],
                                                 expected.begin()),
                                      "peer block copy mismatch");
                            }
                        }
                    }
                }
                (void)cap;
            }
        }
    }
    std::printf("[dist_idx] PASS chunks=%llu block_lists=%llu\n",
                (unsigned long long)chunks_checked, (unsigned long long)block_lists);
}

// ---------------------------------------------------------------------------
// 3. Production index_queries_dist 3-rank CPU runner.

struct RankData {
    hmrt::Engine *e = nullptr;
    hmrt::SeqState seq;
    std::vector<uint8_t> gather;
    std::vector<uint32_t> index_q;
    std::vector<float> index_weights;
    std::vector<uint32_t> index_lengths;
    std::vector<uint32_t> topk;
    std::vector<uint32_t> cand;
    std::vector<uint32_t> dummy_table;
    std::vector<float> dummy_logits;
    std::vector<uint32_t> dummy_scratch;
    std::vector<uint8_t> dummy_pages;
    uint32_t dev_err = 0;
};

RankData *g_rank = nullptr;
ThreadCtx g_kctx[3];

struct Faults {
    int badpage_rank = -1;
    uint32_t raw_err[3] = {0, 0, 0};
    int corrupt_token_rank = -1;
    int corrupt_token_row = -1;
    int corrupt_block_rank = -1;
    int corrupt_block_row = -1;
};

struct ThreadArgs {
    int rank = 0;
    uint32_t base = 0, row = 0, count = 0, n = 0, cap = 0, stride = 0;
    const hmrt::YocoPlan *yoco = nullptr;
    const hmrt::AttentionBatch *batch = nullptr;
    hm_engine_status_t st = HM_ENGINE_OK;
    bool fatal = false;
};

void *dist_thread(void *p) {
    auto *a = static_cast<ThreadArgs *>(p);
    tl_rank = a->rank;
    tl_ctx = &g_kctx[a->rank];
    a->st = hmrt::index_queries_dist(
        *g_rank[a->rank].e, 20u, a->base, a->row, a->count, a->n, 1u, a->stride,
        true, a->cap, a->batch, 0u, a->yoco);
    a->fatal = g_rank[a->rank].e->fabric_fatal.load();
    return nullptr;
}

void init_ranks() {
    g_rank = new RankData[3]();
    for (int r = 0; r < 3; ++r) {
        RankData &rd = g_rank[r];
        rd.e = new hmrt::Engine();
        auto *e = rd.e;
        e->cfg.rank = uint32_t(r);
        e->cfg.world_size = 3u;
        e->stream = nullptr;
        e->device_error = &rd.dev_err;
        rd.gather.resize(hmrt::kGatherBytes);
        e->gather_buf = rd.gather.data();
        e->dist_idx_buf.assign(hmrt::dist_idx::kHostScratchWords, 0u);
        rd.topk.resize(size_t(kTestMaxRows + 1u) * hmrt::kIndexTopK);
        e->topk_pos = rd.topk.data();
        rd.cand.resize(size_t(kTestMaxRows + 1u) * hmrt::kCandidateBlocks);
        e->cand_ids = rd.cand.data();
        rd.index_q.resize((size_t(kTestMaxRows + 1u) * 32u * 68u + 3u) / 4u);
        e->index_q_packed = rd.index_q.data();
        rd.index_weights.resize(size_t(kTestMaxRows + 1u) * hmrt::kIndexHeads);
        e->index_weights = rd.index_weights.data();
        rd.index_lengths.resize(size_t(kTestMaxRows + 1u));
        e->index_lengths = rd.index_lengths.data();
        rd.dummy_table.assign(16384, 0);
        e->seq_page_table_tmp = rd.dummy_table.data();
        rd.dummy_logits.assign(1024, 0.f);
        e->index_logits = rd.dummy_logits.data();
        rd.dummy_scratch.assign(4096, 0);
        e->index_scratch = rd.dummy_scratch.data();
        rd.dummy_pages.assign(65536, 0);
        e->kv_pages = rd.dummy_pages.data();
        e->kv_page_slot_count = 1000u;
        // Kernel stub does not touch maxima; keep a tiny shared aligned dummy.
        static std::vector<float> shared_tmp(64, 0.f);
        e->tmp_f32 = shared_tmp.data();
        e->tmp_f32_bytes = size_t(1) << 40;
        e->slot_seq.assign(hmrt::kMaxSeqSlots, nullptr);
        rd.seq.pages.assign(4096, 0);
        e->slot_seq[0] = &rd.seq;
        e->owner = nullptr;
        e->yoco_skip = true;
        e->dist_index = true;
    }
}

void reset_ranks(const hmrt::StepPlan &plan, const Faults &f, uint32_t base, uint32_t row,
                 uint32_t count) {
    const uint32_t first = base + row;
    const uint32_t last = first + count;
    for (int r = 0; r < 3; ++r) {
        RankData &rd = g_rank[r];
        auto *e = rd.e;
        e->plan = plan;
        e->fabric_fatal.store(false);
        e->device_error = &rd.dev_err;
        rd.dev_err = f.raw_err[r];
        std::fill(e->dist_idx_buf.begin(), e->dist_idx_buf.end(), 0u);
        std::fill(rd.gather.begin(), rd.gather.end(), 0u);
        const uint32_t nrows = std::min<uint32_t>(plan.rows.size(), kTestMaxRows);
        std::fill(rd.topk.begin(), rd.topk.begin() + size_t(nrows) * hmrt::kIndexTopK, kSentinel);
        std::fill(rd.cand.begin(), rd.cand.begin() + size_t(nrows) * hmrt::kCandidateBlocks,
                  kSentinel);
        std::fill(rd.seq.pages.begin(), rd.seq.pages.end(), 0u);
        if (r == f.badpage_rank) rd.seq.pages[0] = e->kv_page_slot_count; // invalid page id
        e->slot_seq.assign(hmrt::kMaxSeqSlots, nullptr);
        e->slot_seq[0] = &rd.seq;
        auto &kc = g_kctx[r];
        kc = {};
        kc.topk_base = rd.topk.data();
        kc.cand_base = rd.cand.data();
        kc.plan = &e->plan;
        kc.rank = r;
        if (r == f.corrupt_token_rank) {
            kc.corrupt_token = true;
            kc.corrupt_token_row = f.corrupt_token_row;
        }
        if (r == f.corrupt_block_rank) {
            kc.corrupt_block = true;
            kc.corrupt_block_row = f.corrupt_block_row;
        }
    }
    // Main-thread calls (compact consumer simulation and guard tests) run as rank 0.
    tl_rank = 0;
    tl_ctx = &g_kctx[0];
    (void)first;
    (void)last;
}

struct DistOutcome {
    hm_engine_status_t st[3]{};
    bool fatal[3]{};
    bool mismatch = false;
    std::vector<GatherRec> transcript;
};

DistOutcome run_dist(const hmrt::StepPlan &plan, const hmrt::YocoPlan *yoco, uint32_t base,
                     uint32_t row, uint32_t count, const Faults &f,
                     const hmrt::AttentionBatch *batch = nullptr) {
    const uint32_t n = plan.rows[base + row].abs_pos + count;
    const uint32_t stride = hmrt::index_stride(n, 1u);
    const uint32_t cap = hmrt::index_chunk_rows(n, false, 1u);
    CHECK(cap > 0, "production index_chunk_rows returned 0");
    reset_ranks(plan, f, base, row, count);
    {
        std::lock_guard<std::mutex> lk(g_gather.mu);
        g_gather.transcript.clear();
        g_gather.mismatch = false;
        g_gather.arrived = 0;
        g_gather.epoch++;
    }
    std::array<ThreadArgs, 3> args{};
    std::array<pthread_t, 3> threads{};
    pthread_attr_t attr;
    CHECK(pthread_attr_init(&attr) == 0, "attr init");
    CHECK(pthread_attr_setstacksize(&attr, 1024u * 1024u) == 0, "stack size");
    for (int r = 0; r < 3; ++r) {
        args[r].rank = r;
        args[r].base = base;
        args[r].row = row;
        args[r].count = count;
        args[r].n = n;
        args[r].cap = cap;
        args[r].stride = stride;
        args[r].yoco = yoco;
        args[r].batch = batch;
        CHECK(pthread_create(&threads[r], &attr, dist_thread, &args[r]) == 0, "pthread_create");
    }
    for (int r = 0; r < 3; ++r) CHECK(pthread_join(threads[r], nullptr) == 0, "pthread_join");
    pthread_attr_destroy(&attr);
    DistOutcome o;
    for (int r = 0; r < 3; ++r) {
        o.st[r] = args[r].st;
        o.fatal[r] = args[r].fatal;
    }
    {
        std::lock_guard<std::mutex> lk(g_gather.mu);
        o.mismatch = g_gather.mismatch;
        o.transcript = g_gather.transcript;
    }
    return o;
}

// Verify production outputs against the deterministic kernel-stub contract.
// expect_all_blocks=true: every rank/row block list valid (wire exchange or live control).
// false: owner rows valid, non-owner rows untouched sentinel (dead wire path).
void verify_outputs(const hmrt::StepPlan &plan, uint32_t base, uint32_t row, uint32_t count,
                    bool expect_all_blocks) {
    std::vector<uint32_t> exp_tok(hmrt::kIndexTopK), exp_blk(hmrt::kCandidateBlocks);
    for (int r = 0; r < 3; ++r) {
        const uint32_t own_lo = hmrt::dist_idx::boundary(count, r);
        const uint32_t own_hi = hmrt::dist_idx::boundary(count, r + 1);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t step = base + row + i;
            CHECK(step < plan.rows.size(), "verify row range");
            const uint32_t len = plan.rows[step].abs_pos + 1u;
            fill_valid_tokens(exp_tok.data(), step, len);
            const uint32_t *tk =
                g_rank[r].topk.data() + size_t(step) * hmrt::kIndexTopK;
            if (!std::equal(tk, tk + hmrt::kIndexTopK, exp_tok.begin()))
                fail("production topk output differs from expected");
            const uint32_t *blk =
                g_rank[r].cand.data() + size_t(step) * hmrt::kCandidateBlocks;
            const bool owned = i >= own_lo && i < own_hi;
            if (expect_all_blocks || owned) {
                fill_valid_blocks(exp_blk.data(), step, len);
                if (!std::equal(blk, blk + hmrt::kCandidateBlocks, exp_blk.begin()))
                    fail("production candidate block output differs from expected");
            } else {
                for (uint32_t j = 0; j < hmrt::kCandidateBlocks; ++j)
                    if (blk[j] != kSentinel)
                        fail("dead non-owner candidate blocks were modified");
            }
        }
    }
}

// Check a run's layout matches build_chunk_plan for observed mode and ranks agree.
void check_transcript(const hmrt::StepPlan &, const hmrt::YocoPlan *, uint32_t base, uint32_t row,
                      uint32_t count, const DistOutcome &o, bool expect_dead, bool expect_wire,
                      uint32_t stride_words, uint32_t cap_rows) {
    (void)base; (void)row;
    if (o.mismatch) fail("ranks disagreed on collective offsets/bytes");
    const uint32_t nc = hmrt::dist_idx::chunk_count(count, expect_wire);
    CHECK(o.transcript.size() == nc, "collective count mismatch");
    for (uint32_t c = 0; c < nc; ++c) {
        hmrt::dist_idx::ChunkPlan cp{};
        CHECK(hmrt::dist_idx::build_chunk_plan(count, expect_wire, c, hmrt::kGatherBytes, cp),
              "reference chunk plan");
        const auto &rec = o.transcript[c];
        CHECK(rec.offsets[0] == cp.byte_offsets[0] && rec.offsets[1] == cp.byte_offsets[1] &&
                  rec.offsets[2] == cp.byte_offsets[2],
              "collective offsets differ from production plan");
        CHECK(rec.bytes[0] == cp.byte_lengths[0] && rec.bytes[1] == cp.byte_lengths[1] &&
                  rec.bytes[2] == cp.byte_lengths[2],
              "collective lengths differ from production plan");
        CHECK(cp.total_bytes <= hmrt::kGatherBytes, "wire cap exceeded");
        const uint32_t expected_words =
            1u + hmrt::kIndexTopK + (expect_wire ? hmrt::kCandidateBlocks : 0u);
        for (int r = 0; r < 3; ++r) {
            if (cp.row_count[r]) {
                CHECK(cp.byte_lengths[r] / 4u == size_t(cp.row_count[r]) * expected_words,
                      "wire row stride mismatch");
                CHECK(stride_words == expected_words, "stride constant");
                CHECK(cp.row_count[r] <= cap_rows, "per-rank cap exceeded");
            }
        }
    }
    (void)expect_dead;
}

// Compact-layer consumer simulation using production index_queries local path.
std::vector<uint32_t> compact_consumers(const hmrt::StepPlan &plan, const hmrt::YocoPlan &yoco,
                                        uint32_t window_start, uint32_t window_count) {
    std::vector<uint32_t> reads;
    // Run on rank 0 buffers; compact layers are local per rank in production.
    reset_ranks(plan, Faults{}, window_start, 0, window_count);
    RankData &rd = g_rank[0];
    ThreadCtx &kc = g_kctx[0];
    kc.compact_reads = &reads;
    const unsigned layers[4] = {24u, 28u, 32u, 36u};
    for (unsigned L : layers) {
        const auto spans = yoco.spans(L, window_start, window_count);
        for (const auto &sp : spans) {
            if (sp.kv_only) continue; // target_stage runs KV prologue, not index_queries
            const uint32_t n = rd.e->plan.rows[sp.first].abs_pos + sp.count;
            const uint32_t cap = hmrt::index_chunk_rows(n, true, 1u);
            if (!cap) fail("compact index_chunk_rows=0");
            const hm_engine_status_t st = hmrt::index_queries(
                *rd.e, L, sp.first, 0u, sp.count, n, nullptr, 0u, false, true, nullptr);
            CHECK(st == HM_ENGINE_OK, "compact production index_queries failed");
        }
    }
    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    return reads;
}

void test_pipe_turns() {
    using namespace hmrt;
    // Production PipeTurns must complete phases whose two lanes post unequal
    // collective counts (dead/live layer-20 chunk counts differ).
    for (int trial = 0; trial < 3; ++trial) {
        PipeTurns turns;
        std::mutex mu;
        std::vector<std::pair<unsigned, int>> order;
        const int counts[2][4] = {{3, 0, 1, 2}, {1, 2, 3, 0}};
        auto lane_fn = [&](unsigned lane) {
            for (int phase = 0; phase < 4; ++phase) {
                for (int i = 0; i < counts[lane][phase]; ++i) {
                    auto st = turns.submit(lane, [&] {
                        std::lock_guard<std::mutex> lk(mu);
                        order.push_back({lane, phase});
                        return HM_ENGINE_OK;
                    });
                    CHECK(st == HM_ENGINE_OK, "PipeTurns submit failed");
                }
                CHECK(turns.boundary(lane) == HM_ENGINE_OK, "PipeTurns boundary failed");
            }
        };
        std::thread a(lane_fn, 0u), b(lane_fn, 1u);
        a.join();
        b.join();
        size_t total = 0;
        for (int ph = 0; ph < 4; ++ph)
            total += counts[0][ph] + counts[1][ph];
        CHECK(order.size() == total, "PipeTurns lost collectives");
    }
    std::printf("[pipe] PASS unequal collective counts across lanes\n");
}

void test_production_runner() {
    using namespace hmrt;
    init_ranks();
    CHECK(sizeof(Engine) < 4u * 1024u * 1024u, "Engine unexpectedly large");

    // A. live whole-step, including per-rank-candidate empty tails.
    for (uint32_t count : {3u, 4u, 341u, 1024u, 1704u, 2048u, 4096u}) {
        const uint32_t p0 = 32768u;
        const StepPlan plan =
            make_plan(p0, count, p0 + count, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {count - 1});
        const YocoPlan yoco(plan, p0, 0, true, make_cuts({}));
        CHECK(yoco.active(), "live scenario yoco inactive");
        CHECK(!yoco.late_dead(0, count), "live scenario late_dead true");
        const Faults f;
        DistOutcome dead = run_dist(plan, &yoco, 0, 0, count, f);
        verify_outputs(plan, 0, 0, count, true);
        DistOutcome ctrl = run_dist(plan, nullptr, 0, 0, count, f);
        verify_outputs(plan, 0, 0, count, true);
        for (int r = 0; r < 3; ++r) {
            CHECK(dead.st[r] == HM_ENGINE_OK && ctrl.st[r] == HM_ENGINE_OK, "live status");
            CHECK(!dead.fatal[r] && !ctrl.fatal[r], "live fatal");
        }
        check_transcript(plan, &yoco, 0, 0, count, dead, false, true,
                         dist_idx::stride_words(true), dist_idx::per_rank_cap(true));
        check_transcript(plan, &yoco, 0, 0, count, ctrl, false, true,
                         dist_idx::stride_words(true), dist_idx::per_rank_cap(true));
        CHECK(dead.transcript.size() == ctrl.transcript.size(), "live transcript size");
        for (size_t i = 0; i < dead.transcript.size(); ++i) {
            CHECK(dead.transcript[i].bytes[0] == ctrl.transcript[i].bytes[0] &&
                      dead.transcript[i].bytes[1] == ctrl.transcript[i].bytes[1] &&
                      dead.transcript[i].bytes[2] == ctrl.transcript[i].bytes[2],
                  "live patched differs from control frame bytes");
        }
        auto reads = compact_consumers(plan, yoco, 0, count);
        CHECK(reads.empty() || !yoco.late_dead(0, count), "unexpected compact read");
        std::printf("[runner] live count=%u chunks=%zu bytes/chunk0=%zu\n", count,
                    dead.transcript.size(), dead.transcript.empty() ? 0 : dead.transcript[0].total());
    }

    // B. all-dead chunk: frames are token-only; tokens match control, blocks only owner.
    for (uint32_t count : {4u, 512u, 1024u}) {
        const uint32_t p0 = 32768u;
        const uint32_t total = 65536u;
        const StepPlan plan = make_plan(p0, count, total, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                        {}, 1, 0, 0, 1, false);
        const YocoPlan yoco(plan, p0, 0, true, make_cuts({}));
        CHECK(yoco.active() && yoco.late_dead(0, count), "dead scenario should be dead");
        const Faults f;
        DistOutcome dead = run_dist(plan, &yoco, 0, 0, count, f);
        for (int r = 0; r < 3; ++r) CHECK(dead.st[r] == HM_ENGINE_OK, "dead status");
        verify_outputs(plan, 0, 0, count, false);
        DistOutcome ctrl = run_dist(plan, nullptr, 0, 0, count, f);
        verify_outputs(plan, 0, 0, count, true);
        for (int r = 0; r < 3; ++r)
            CHECK(ctrl.st[r] == HM_ENGINE_OK, "control dead status");
        check_transcript(plan, &yoco, 0, 0, count, dead, true, false, dist_idx::stride_words(false),
                         dist_idx::per_rank_cap(false));
        CHECK(dead.transcript[0].total() < ctrl.transcript[0].total(), "dead path not smaller");
        auto reads = compact_consumers(plan, yoco, 0, count);
        CHECK(reads.empty(), "compact layer read rows in all-dead step");
        std::printf("[runner] dead count=%u chunks=%zu dead_bytes=%zu live_bytes=%zu\n", count,
                    dead.transcript.size(), transcript_total(dead.transcript),
                    transcript_total(ctrl.transcript));
    }

    // C. split 4096: rows [0,2048) dead, [2048,4096) live. Ping-pong, tiles, subwindows.
    {
        const uint32_t p0 = 32768u, rows = 4096u;
        const StepPlan plan = make_plan(p0, rows, p0 + rows,
                                        HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {rows - 1});
        const YocoPlan yoco(plan, p0, 0, true, make_cuts({}));
        CHECK(yoco.active(), "split4096 inactive");
        CHECK(yoco.late_dead(0, 2048) && !yoco.late_dead(0, 2049), "split4096 dead boundary");
        CHECK(yoco.late_dead(0, 2048) && !yoco.late_dead(2048, 2048), "split4096 halves");
        CHECK(yoco.late_dead(2047, 1) && !yoco.late_dead(2048, 1), "split4096 row boundary");
        // Lane A dead, lane B live (ping-pong cut = 2048).
        const Faults f;
        for (auto [name, base, count, dead_expect] :
             std::vector<std::tuple<const char *, uint32_t, uint32_t, bool>>{
                 {"laneA", 0, 2048, true},
                 {"laneB", 2048, 2048, false},
                 {"sub_dead", 100, 1000, true},
                 {"sub_live", 2000, 500, false},
                 {"whole", 0, 4096, false}}) {
            CHECK(yoco.late_dead(base, count) == dead_expect, "split subwindow dead mismatch");
            DistOutcome o = run_dist(plan, &yoco, base, 0, count, f);
            for (int r = 0; r < 3; ++r) CHECK(o.st[r] == HM_ENGINE_OK, "split run status");
            const bool full_cand = !dead_expect;
            verify_outputs(plan, base, 0, count, full_cand);
            DistOutcome ctrl = run_dist(plan, nullptr, base, 0, count, f);
            verify_outputs(plan, base, 0, count, true);
            for (int r = 0; r < 3; ++r) CHECK(ctrl.st[r] == HM_ENGINE_OK, "split ctrl");
            if (dead_expect) {
                check_transcript(plan, &yoco, base, 0, count, o, true, false, dist_idx::stride_words(false),
                                 dist_idx::per_rank_cap(false));
                CHECK(o.transcript[0].total() < ctrl.transcript[0].total(), "split dead not smaller");
            } else {
                check_transcript(plan, &yoco, base, 0, count, o, false, true,
                                 dist_idx::stride_words(true), dist_idx::per_rank_cap(true));
                CHECK(o.transcript[0].bytes[0] == ctrl.transcript[0].bytes[0],
                      "split live bytes differ");
            }
            auto reads = compact_consumers(plan, yoco, base, count);
            if (dead_expect) {
                CHECK(reads.empty(), "compact read in dead split subwindow");
            } else {
                for (uint32_t r : reads) CHECK(!yoco.late_dead(r, 1), "read dead row in live split");
            }
            std::printf("[runner] split %s base=%u count=%u dead=%d reads=%zu\n", name, base,
                        count, dead_expect ? 1 : 0, reads.size());
        }
        // Layer-24 spans must skip kv_only rows 1920..2047 even in live whole window,
        // and consumer simulation must log only rows [2048,4096).
        auto reads = compact_consumers(plan, yoco, 0, 4096);
        CHECK(reads.size() == 2048 && reads.front() == 2048 && reads.back() == 4095,
              "compact consumer set for split4096 not exact");
        CHECK(!yoco.late_dead(0, 4096), "whole split4096 should be live");
    }

    // D. dead multi-chunk with empty rank tail (count 5111) and bad-page empty tail.
    {
        const uint32_t p0 = 32768u, rows = 5111u;
        const uint32_t total = 65536u;
        const StepPlan plan = make_plan(p0, rows, total, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                        {}, 1, 0, 0, 1, false);
        const YocoPlan yoco(plan, p0, 0, true, make_cuts({}));
        CHECK(yoco.active() && yoco.late_dead(0, rows), "5111 should be dead");
        const Faults f;
        DistOutcome o = run_dist(plan, &yoco, 0, 0, rows, f);
        for (int r = 0; r < 3; ++r) CHECK(o.st[r] == HM_ENGINE_OK, "5111 status");
        check_transcript(plan, &yoco, 0, 0, rows, o, true, false, dist_idx::stride_words(false),
                         dist_idx::per_rank_cap(false));
        CHECK(o.transcript.size() == 2, "5111 expected 2 dead chunks");
        CHECK(o.transcript[1].bytes[2] == 4u && o.transcript[1].bytes[0] > 4u &&
                  o.transcript[1].bytes[1] > 4u,
              "5111 empty tail slice layout");
        verify_outputs(plan, 0, 0, rows, false);
        DistOutcome ctrl = run_dist(plan, nullptr, 0, 0, rows, f);
        for (int r = 0; r < 3; ++r) CHECK(ctrl.st[r] == HM_ENGINE_OK, "5111 ctrl status");
        verify_outputs(plan, 0, 0, rows, true);
        // Error on the rank that owns zero rows in chunk 1 (rank 2 with count 5111).
        Faults bad = f;
        bad.badpage_rank = 2;
        DistOutcome ob = run_dist(plan, &yoco, 0, 0, rows, bad);
        for (int r = 0; r < 3; ++r) {
            CHECK(ob.st[r] == HM_ENGINE_E_HIP, "5111 badpage not error");
            CHECK(!ob.fatal[r], "bad page should not set fabric_fatal");
        }
        DistOutcome cb = run_dist(plan, nullptr, 0, 0, rows, bad);
        for (int r = 0; r < 3; ++r) {
            CHECK(cb.st[r] == HM_ENGINE_E_HIP, "5111 ctrl badpage not error");
            CHECK(!cb.fatal[r], "ctrl bad page fatal changed");
        }
        // Corrupt block on row 1703: owned by rank 0, in chunk 1's single row
        // while ranks 1/2 have non-empty/empty tail slices.
        Faults blk = f;
        blk.corrupt_block_rank = 0;
        blk.corrupt_block_row = 1703;
        DistOutcome oblk = run_dist(plan, &yoco, 0, 0, rows, blk);
        for (int r = 0; r < 3; ++r) {
            CHECK(oblk.st[r] == HM_ENGINE_E_HIP, "5111 dead tail corrupt block not error");
            CHECK(oblk.fatal[r], "5111 dead tail corrupt block fatal not set");
        }
        DistOutcome cblk = run_dist(plan, nullptr, 0, 0, rows, blk);
        for (int r = 0; r < 3; ++r) {
            CHECK(cblk.st[r] == HM_ENGINE_E_HIP, "5111 ctrl tail corrupt block not error");
            CHECK(cblk.fatal[r], "5111 ctrl tail corrupt block fatal not set");
        }
        std::printf("[runner] 5111 dead chunks=%zu dead_bytes=%zu live_bytes=%zu tail_bytes=%zu/%zu/%zu badpage=%d tailblk=%d\n",
                    o.transcript.size(), transcript_total(o.transcript),
                    transcript_total(ctrl.transcript), o.transcript[1].bytes[0],
                    o.transcript[1].bytes[1], o.transcript[1].bytes[2], int(ob.st[2]),
                    int(oblk.st[0]));
    }

    // D2. non-page-aligned continuation start: dead whole chunk + live control.
    {
        const uint32_t p0 = 33001u, count = 512u;
        const StepPlan dead_plan = make_plan(p0, count, 65536u,
                                             HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 1, 0, 0,
                                             1, false);
        const YocoPlan ydead(dead_plan, p0, 0, true, make_cuts({}));
        CHECK(ydead.active() && ydead.late_dead(0, count), "nonaligned dead scenario");
        const Faults f;
        DistOutcome o = run_dist(dead_plan, &ydead, 0, 0, count, f);
        for (int r = 0; r < 3; ++r) CHECK(o.st[r] == HM_ENGINE_OK, "nonaligned dead status");
        check_transcript(dead_plan, &ydead, 0, 0, count, o, true, false,
                         dist_idx::stride_words(false), dist_idx::per_rank_cap(false));
        verify_outputs(dead_plan, 0, 0, count, false);
        DistOutcome ctrl = run_dist(dead_plan, nullptr, 0, 0, count, f);
        verify_outputs(dead_plan, 0, 0, count, true);
        const StepPlan live_plan = make_plan(p0, count, p0 + count,
                                             HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {count - 1});
        const YocoPlan ylive(live_plan, p0, 0, true, make_cuts({}));
        CHECK(ylive.active() && !ylive.late_dead(0, count), "nonaligned live scenario");
        DistOutcome ol = run_dist(live_plan, &ylive, 0, 0, count, f);
        for (int r = 0; r < 3; ++r) CHECK(ol.st[r] == HM_ENGINE_OK, "nonaligned live status");
        verify_outputs(live_plan, 0, 0, count, true);
        DistOutcome ctrll = run_dist(live_plan, nullptr, 0, 0, count, f);
        verify_outputs(live_plan, 0, 0, count, true);
        std::printf("[runner] nonaligned p0=%u PASS\n", p0);
    }

    // E. partial cache hit, cuts/prefix endpoints, dead tail and live prefix.
    {
        const uint32_t p0 = 32768u, rows = 1024u, total = 65536u;
        const uint32_t cut = p0 + 512u;
        const StepPlan plan = make_plan(p0, rows, total, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                        {}, 1, 0, 0, 1, false);
        const YocoPlan yoco(plan, p0, p0, true, make_cuts({cut}));
        CHECK(yoco.active(), "partial cut inactive");
        CHECK(!yoco.late_dead(0, 512), "cut cone should cover rows 0..511");
        CHECK(yoco.late_dead(512, 512), "rows after cut 512 should be dead");
        CHECK(!yoco.late_dead(0, 1024), "whole overlap must stay live");
        const Faults f;
        for (auto [base, count, dead_expect] :
             std::vector<std::tuple<uint32_t, uint32_t, bool>>{
                 {0, 1024, false}, {0, 512, false}, {512, 512, true}, {500, 12, false}}) {
            CHECK(yoco.late_dead(base, count) == dead_expect, "cut subwindow dead mismatch");
            DistOutcome o = run_dist(plan, &yoco, base, 0, count, f);
            for (int r = 0; r < 3; ++r) CHECK(o.st[r] == HM_ENGINE_OK, "cut run status");
            verify_outputs(plan, base, 0, count, !dead_expect);
            DistOutcome ctrl = run_dist(plan, nullptr, base, 0, count, f);
            for (int r = 0; r < 3; ++r) CHECK(ctrl.st[r] == HM_ENGINE_OK, "cut ctrl status");
            verify_outputs(plan, base, 0, count, true);
            auto reads = compact_consumers(plan, yoco, base, count);
            if (dead_expect) CHECK(reads.empty(), "compact read in dead cut subwindow");
            else for (uint32_t r : reads) CHECK(!yoco.late_dead(r, 1), "read dead cut row");
            check_transcript(plan, &yoco, base, 0, count, o, dead_expect, !dead_expect,
                             dead_expect ? dist_idx::stride_words(false) : dist_idx::stride_words(true),
                             dead_expect ? dist_idx::per_rank_cap(false)
                                         : dist_idx::per_rank_cap(true));
        }
        // Partial cache with prefix target and cuts far ahead: whole chunk dead.
        const StepPlan plan2 = make_plan(p0, 512u, 100000u, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                         {}, 1, 0, 0, 1, false);
        const YocoPlan yoco2(plan2, p0, 65536u, true, make_cuts({90000u, 95000u}));
        CHECK(yoco2.active() && yoco2.late_dead(0, 512), "far prefix/cuts should be dead");
        DistOutcome o2 = run_dist(plan2, &yoco2, 0, 0, 512u, f);
        for (int r = 0; r < 3; ++r) CHECK(o2.st[r] == HM_ENGINE_OK, "far prefix status");
        check_transcript(plan2, &yoco2, 0, 0, 512u, o2, true, false, dist_idx::stride_words(false),
                         dist_idx::per_rank_cap(false));
        auto reads2 = compact_consumers(plan2, yoco2, 0, 512u);
        CHECK(reads2.empty(), "far prefix compact read");
        std::printf("[runner] partial-cache cut prefix PASS\n");
    }

    // F. emit boundary scenarios (middle emit creates separated live cone).
    {
        const uint32_t p0 = 32768u, rows = 4096u, total = 65536u;
        const uint32_t emit = 3000u;
        const StepPlan plan = make_plan(p0, rows, total, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                        {emit}, 1, 0, 0, 1, false);
        const YocoPlan yoco(plan, p0, 0, true, make_cuts({}));
        CHECK(yoco.active(), "emit inactive");
        CHECK(yoco.late_dead(0, 896) && !yoco.late_dead(896, 1), "emit cone start boundary");
        CHECK(!yoco.late_dead(emit, 1) && !yoco.late_dead(emit, rows - emit),
              "emit endpoint inclusive last row cone");
        CHECK(yoco.late_dead(emit + 1, rows - emit - 1), "rows after emit endpoint dead");
        const Faults f;
        for (auto [base, count, dead_expect] :
             std::vector<std::tuple<uint32_t, uint32_t, bool>>{
                 {0, 896, true}, {896, 2105, false}, {emit, 1, false},
                 {emit + 1, rows - emit - 1, true}}) {
            CHECK(yoco.late_dead(base, count) == dead_expect, "emit subwindow dead mismatch");
            DistOutcome o = run_dist(plan, &yoco, base, 0, count, f);
            for (int r = 0; r < 3; ++r) CHECK(o.st[r] == HM_ENGINE_OK, "emit run status");
            verify_outputs(plan, base, 0, count, !dead_expect);
            DistOutcome ctrl = run_dist(plan, nullptr, base, 0, count, f);
            for (int r = 0; r < 3; ++r) CHECK(ctrl.st[r] == HM_ENGINE_OK, "emit ctrl status");
            verify_outputs(plan, base, 0, count, true);
            auto reads = compact_consumers(plan, yoco, base, count);
            if (dead_expect) CHECK(reads.empty(), "emit dead compact read");
            else for (uint32_t r : reads) CHECK(!yoco.late_dead(r, 1), "emit live read dead row");
            check_transcript(plan, &yoco, base, 0, count, o, dead_expect, !dead_expect,
                             dead_expect ? dist_idx::stride_words(false) : dist_idx::stride_words(true),
                             dead_expect ? dist_idx::per_rank_cap(false)
                                         : dist_idx::per_rank_cap(true));
        }
        // emit on first row: only row 0 cone live, rest dead.
        const StepPlan plan0 = make_plan(p0, 512u, total, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
                                         {0u}, 1, 0, 0, 1, false);
        const YocoPlan y0(plan0, p0, 0, true, make_cuts({}));
        CHECK(!y0.late_dead(0, 1) && y0.late_dead(1, 511), "emit row0 boundary");
        std::printf("[runner] emit-boundary PASS\n");
    }

    // G. error/status parity: corrupt token/block, device error, bad page, fatal protocol.
    {
        const uint32_t p0 = 32768u;
        const uint32_t count = 1024u;
        // Dead all rows, live all rows controls.
        const StepPlan dead_plan = make_plan(p0, count, 65536u,
                                             HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {}, 1, 0, 0, 1,
                                             false);
        const YocoPlan ydead(dead_plan, p0, 0, true, make_cuts({}));
        const StepPlan live_plan = make_plan(p0, count, p0 + count,
                                             HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {count - 1});
        const YocoPlan ylive(live_plan, p0, 0, true, make_cuts({}));
        CHECK(ydead.late_dead(0, count) && !ylive.late_dead(0, count), "error base planes");
        struct Ev {
            const char *name;
            Faults f;
            hm_engine_status_t expect;
            bool expect_fatal;
        };
        std::vector<Ev> evs;
        auto add = [&](const char *name, Faults f, hm_engine_status_t st, bool fatal) {
            evs.push_back({name, f, st, fatal});
        };
        {
            Faults f; add("badpage_rank0", f, HM_ENGINE_E_HIP, false);
            evs.back().f.badpage_rank = 0;
        }
        {
            Faults f; f.badpage_rank = 1; add("badpage_rank1", f, HM_ENGINE_E_HIP, false);
        }
        {
            Faults f; f.raw_err[0] = 3u; add("dev_nonfinite", f, HM_ENGINE_E_HIP, false);
        }
        {
            Faults f; f.raw_err[1] = 1u; add("dev_invalidarg", f, HM_ENGINE_E_HIP, false);
        }
        {
            Faults f; f.raw_err[2] = 7u; add("dev_unknown_fatal", f, HM_ENGINE_E_HIP, true);
        }
        {
            Faults f; f.corrupt_token_rank = 0; f.corrupt_token_row = 0;
            add("corrupt_token_owner0", f, HM_ENGINE_E_HIP, true);
        }
        {
            Faults f; f.corrupt_block_rank = 0; f.corrupt_block_row = 0;
            add("corrupt_block_owner0", f, HM_ENGINE_E_HIP, true);
        }
        // Corrupt block on a row owned by rank 1 (offset 341..681 in live; dead owned rank1 too).
        {
            Faults f; f.corrupt_block_rank = 1; f.corrupt_block_row = 400;
            add("corrupt_block_owner1", f, HM_ENGINE_E_HIP, true);
        }
        {
            Faults f; f.badpage_rank = 0; f.corrupt_block_rank = 1;
            f.corrupt_block_row = 400;
            add("mixed_badpage_and_block", f, HM_ENGINE_E_HIP, true);
        }
        {
            Faults f; f.corrupt_token_rank = 0; f.corrupt_token_row = 0;
            f.badpage_rank = 1;
            add("mixed_badpage_and_token", f, HM_ENGINE_E_HIP, true);
        }
        for (const auto &ev : evs) {
            for (int mode = 0; mode < 2; ++mode) {
                const bool dead_mode = mode == 0;
                const StepPlan &plan = dead_mode ? dead_plan : live_plan;
                const YocoPlan &y = dead_mode ? ydead : ylive;
                CHECK(y.late_dead(0, count) == dead_mode, "error mode plane mismatch");
                DistOutcome o = run_dist(plan, &y, 0, 0, count, ev.f);
                DistOutcome ctrl = run_dist(plan, nullptr, 0, 0, count, ev.f);
                for (int r = 0; r < 3; ++r) {
                    if (o.st[r] != ev.expect)
                        std::fprintf(stderr, "ev=%s dead=%d rank=%d st=%d ctrl=%d\n", ev.name,
                                     int(dead_mode), r, int(o.st[r]), int(ctrl.st[r]));
                    CHECK(o.st[r] == ev.expect, "patched error status mismatch");
                    CHECK(ctrl.st[r] == ev.expect, "control error status mismatch");
                    CHECK(o.fatal[r] == ev.expect_fatal, "patched fabric_fatal mismatch");
                    CHECK(ctrl.fatal[r] == ev.expect_fatal, "control fabric_fatal mismatch");
                }
            }
            std::printf("[runner] error %s PASS\n", ev.name);
        }
    }

    // H. nontarget shape and graph/compact guards (production dist_idx::eligible).
    {
        using namespace hmrt::dist_idx;
        CHECK(eligible(true, 3, 0, 4, 40000, false, false, true), "eligible baseline");
        CHECK(!eligible(true, 2, 0, 4, 40000, false, false, true), "world size 2 eligible?");
        CHECK(!eligible(true, 3, 3, 4, 40000, false, false, true), "rank 3 eligible?");
        CHECK(!eligible(true, 3, 0, 4, 40000, true, false, true), "compact eligible?");
        CHECK(!eligible(true, 3, 0, 4, 40000, false, true, true), "in_graph eligible?");
        CHECK(!eligible(false, 3, 0, 4, 40000, false, false, true), "disabled eligible?");
        CHECK(!eligible(true, 3, 0, 4, 32767, false, false, true), "low groups eligible?");
        CHECK(!eligible(true, 3, 0, 3, 40000, false, false, true), "prefill rows3 eligible?");
        CHECK(eligible(true, 3, 0, 4, 40000, false, false, true), "prefill rows4 eligible?");
        CHECK(eligible(true, 3, 0, 3, 40000, false, false, false), "decode rows3 eligible?");
        CHECK(!eligible(true, 3, 0, 2, 40000, false, false, false), "decode rows2 eligible?");
        // Direct index_queries_dist world_size/rank guards must not touch collectives.
        const StepPlan plan = make_plan(32768u, 4u, 36864u,
                                        HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {3u});
        const YocoPlan yoco(plan, 32768u, 0, true, make_cuts({}));
        const uint32_t n = 36864u;
        const uint32_t stride = index_stride(n, 1u);
        const uint32_t cap = index_chunk_rows(n, false, 1u);
        reset_ranks(plan, Faults{}, 0, 0, 4u);
        for (auto [rank, world] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 2}, {3, 3}}) {
            g_rank[0].e->cfg.rank = rank;
            g_rank[0].e->cfg.world_size = world;
            {
                std::lock_guard<std::mutex> lk(g_gather.mu);
                g_gather.transcript.clear();
            }
            const auto st = index_queries_dist(*g_rank[0].e, 20u, 0u, 0u, 4u, n, 1u, stride,
                                               true, cap, nullptr, 0u, &yoco);
            CHECK(st == HM_ENGINE_E_PROTOCOL, "nontarget world/rank guard status");
            CHECK(g_gather.transcript.empty(), "nontarget shape touched collective");
        }
        g_rank[0].e->cfg.rank = 0u;
        g_rank[0].e->cfg.world_size = 3u;
        // in_graph=true forces local chunk path, no collective, blocks generated locally.
        reset_ranks(plan, Faults{}, 0, 0, 4u);
        {
            std::lock_guard<std::mutex> lk(g_gather.mu);
            g_gather.transcript.clear();
        }
        const uint32_t big_n = 40000u;
        const uint32_t big_cap = index_chunk_rows(big_n, false, 1u);
        const auto gst = index_queries(*g_rank[0].e, 20u, 0u, 0u, 4u, big_n, nullptr, 0u,
                                       true, true, &yoco);
        CHECK(gst == HM_ENGINE_OK, "in_graph local index path failed");
        CHECK(g_gather.transcript.empty(), "in_graph path used distributed collective");
        // Non-null AttentionBatch must keep full wire exchange even when yoco says dead.
        {
            const StepPlan bplan = make_plan(32768u, 512u, 65536u,
                                             HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, {});
            const YocoPlan byoco(bplan, 32768u, 0, true, make_cuts({}));
            CHECK(byoco.late_dead(0, 512), "batch guard plan should be dead");
            AttentionBatch batch{};
            Run run{0u, 0u, 512u, 32768u, 0};
            CHECK(batch.append(run, 1u), "AttentionBatch append failed");
            const Faults f;
            DistOutcome o = run_dist(bplan, &byoco, 0, 0, 512u, f, &batch);
            for (int r = 0; r < 3; ++r)
                CHECK(o.st[r] == HM_ENGINE_OK, "batch guard status");
            check_transcript(bplan, &byoco, 0, 0, 512u, o, false, true,
                             dist_idx::stride_words(true), dist_idx::per_rank_cap(true));
            verify_outputs(bplan, 0, 0, 512u, true);
            DistOutcome ctrl = run_dist(bplan, nullptr, 0, 0, 512u, f, &batch);
            for (int r = 0; r < 3; ++r) CHECK(ctrl.st[r] == HM_ENGINE_OK, "batch ctrl");
            verify_outputs(bplan, 0, 0, 512u, true);
            std::printf("[runner] nonnull-batch guard PASS\n");
        }
        // small n identity path must not read/distribute blocks either.
        {
            std::lock_guard<std::mutex> lk(g_gather.mu);
            g_gather.transcript.clear();
        }
        g_identity_calls.store(0);
        const auto ist = index_queries(*g_rank[0].e, 20u, 0u, 0u, 4u, 128u, nullptr, 0u,
                                       false, true, &yoco);
        CHECK(ist == HM_ENGINE_OK, "identity index path failed");
        CHECK(g_identity_calls.load() == 1, "identity path did not call fill_identity_topk");
        CHECK(g_gather.transcript.empty(), "identity path used collective");
        (void)big_cap;
    }
    std::printf("[runner] PASS\n");
}

} // namespace

int main() {
    std::printf("c05r2 independent CPU harness (production forward.cpp + schedule.cpp)\n");
    test_model();
    test_dist_idx();
    test_pipe_turns();
    test_production_runner();
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
