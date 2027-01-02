#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace hmrt::dspine2_save_batch {

inline constexpr uint32_t kNoId = std::numeric_limits<uint32_t>::max();
inline constexpr size_t kMaxSaveRequests = 256u;
inline constexpr size_t kMaxSaveWindows = 320u;
inline constexpr size_t kMaxChunkSlices = 320u;

struct SaveBatchLimits {
    uint32_t hidden = 0;
    uint32_t kv_dim = 0;
    uint32_t aux_layers = 0;
    uint32_t aux_rank_local = 0;
    uint32_t max_swa_cols = 0;
    uint32_t swa_tmp_rows = 0;
    uint32_t attn_out_rows = 0;
    uint32_t rdma_chunk_elems = 0;
    size_t tmp_bf16_bytes = 0;
    size_t tmp_f32_bytes = 0;
};

struct CaptureEntry {
    uint32_t end = 0;
    uint32_t id = kNoId;
};

struct SaveRequestDesc {
    uint32_t start_pos = 0;
    uint32_t first = 0;
    uint32_t count = 0;
    std::span<const CaptureEntry> captures{};
};

struct SaveWindowPlan {
    uint32_t req_index = 0;
    uint32_t win_first = 0;
    uint32_t win_n = 0;
    uint32_t prefix_id = kNoId;
    bool is_req_last = false;
};

struct FrameTailPlan {
    uint32_t req_index = 0;
    uint32_t copy_last_cap_id = kNoId;
    uint32_t last_row = 0;
};

template <size_t MaxWindows>
struct SaveWindowPlanStorage {
    std::array<SaveWindowPlan, MaxWindows> windows{};
    std::array<FrameTailPlan, kMaxSaveRequests> tails{};
    size_t win_count = 0;
    size_t req_count = 0;
};

struct ChunkSlice {
    uint32_t win_index = 0;
    uint32_t win_first = 0;
    uint32_t win_n = 0;
    uint32_t dst_off = 0;
    bool is_win_end = false;
};

struct ChunkCursor {
    size_t win_idx = 0;
    uint32_t win_off = 0;
};

struct ChunkPlan {
    std::array<ChunkSlice, kMaxChunkSlices> slices{};
    uint32_t slice_count = 0;
    uint32_t total_n = 0;
    uint32_t first_row = 0;
    bool contiguous = true;
};

enum class PlanStatus {
    Ok,
    InvalidWindow,
    InvalidCaptureOrder,
    Overflow,
};

// Strict allowlist parser for HALOMESH_DSPINE2_BATCH_SAVE (unset -> false, "0", "1").
inline bool parse_bool_flag(const char *value, bool &out) {
    if (!value) {
        out = false;
        return true;
    }
    if (value[0] == '0' && value[1] == '\0') {
        out = false;
        return true;
    }
    if (value[0] == '1' && value[1] == '\0') {
        out = true;
        return true;
    }
    return false;
}

inline uint32_t max_chunk_rows(const SaveBatchLimits &l) {
    if (!l.hidden || !l.kv_dim || !l.aux_layers || !l.aux_rank_local || !l.max_swa_cols ||
        l.max_swa_cols > l.hidden || !l.swa_tmp_rows || !l.attn_out_rows || !l.rdma_chunk_elems) {
        return 0u;
    }
    constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
    static_assert(sizeof(size_t) >= 8u);
    const size_t aux_mult = size_t(l.aux_layers) + 3u;
    if (aux_mult > kMaxSize / l.hidden) return 0u;
    const size_t hidden_terms = aux_mult * l.hidden;
    const size_t rank_terms = size_t(l.aux_rank_local) * 2u;
    if (rank_terms > kMaxSize - hidden_terms) return 0u;
    if (l.max_swa_cols > kMaxSize - (hidden_terms + rank_terms)) return 0u;
    const size_t bf16_elems_per_row = hidden_terms + rank_terms + l.max_swa_cols;
    if (bf16_elems_per_row > kMaxSize / sizeof(uint16_t)) return 0u;
    const size_t bf16_bytes_per_row = bf16_elems_per_row * sizeof(uint16_t);

    const size_t f32_elems_per_row = std::max(size_t(l.hidden), size_t(l.kv_dim) * 3u);
    if (f32_elems_per_row > kMaxSize / sizeof(float)) return 0u;
    const size_t f32_bytes_per_row = f32_elems_per_row * sizeof(float);

    const size_t bf16_rows = l.tmp_bf16_bytes / bf16_bytes_per_row;
    const size_t f32_rows = l.tmp_f32_bytes / f32_bytes_per_row;
    const size_t rdma_rows = size_t(l.rdma_chunk_elems) / f32_elems_per_row;
    const size_t cap = std::min({size_t(l.swa_tmp_rows), size_t(l.attn_out_rows), bf16_rows,
                                 f32_rows, rdma_rows});
    return static_cast<uint32_t>(std::min<size_t>(cap, std::numeric_limits<uint32_t>::max()));
}

inline size_t swa_slice_elem_offset(uint32_t stage, uint32_t total_n, uint32_t dst_off,
                                    uint32_t kv_dim) {
    return (size_t(stage) * total_n + dst_off) * kv_dim;
}

template <size_t MaxWindows>
inline PlanStatus plan_save_windows(std::span<const SaveRequestDesc> reqs, uint32_t window_size,
                                    SaveWindowPlanStorage<MaxWindows> &out) {
    out.win_count = 0u;
    out.req_count = reqs.size();
    if (!window_size) return PlanStatus::InvalidWindow;
    if (reqs.size() > kMaxSaveRequests) return PlanStatus::Overflow;

    for (size_t ri = 0; ri < reqs.size(); ++ri) {
        const auto &req = reqs[ri];
        if (!req.count) continue;
        if (req.count > std::numeric_limits<uint32_t>::max() - req.first)
            return PlanStatus::Overflow;
        if (req.count > std::numeric_limits<uint32_t>::max() - req.start_pos)
            return PlanStatus::Overflow;

        const size_t req_win_begin = out.win_count;
        uint32_t cut = 0u;
        uint32_t last_cap_id = kNoId;
        const uint32_t start = req.start_pos;
        const uint32_t frame_end = start + req.count;

        for (const auto &cap : req.captures) {
            if (cap.end <= start || cap.end > frame_end) continue;
            const uint32_t span_end = cap.end - start;
            if (span_end <= cut) return PlanStatus::InvalidCaptureOrder;
            const uint32_t n = std::min<uint32_t>(span_end - cut, window_size);
            if (out.win_count >= MaxWindows) return PlanStatus::Overflow;
            out.windows[out.win_count++] = SaveWindowPlan{
                static_cast<uint32_t>(ri),
                req.first + span_end - n,
                n,
                cap.id,
                false,
            };
            cut = span_end;
            last_cap_id = cap.id;
        }

        const uint32_t tail_n = std::min<uint32_t>(req.count - cut, window_size);
        if (tail_n) {
            if (out.win_count >= MaxWindows) return PlanStatus::Overflow;
            out.windows[out.win_count++] = SaveWindowPlan{
                static_cast<uint32_t>(ri),
                req.first + req.count - tail_n,
                tail_n,
                kNoId,
                false,
            };
        }
        if (out.win_count > req_win_begin) out.windows[out.win_count - 1u].is_req_last = true;
        out.tails[ri] = FrameTailPlan{
            static_cast<uint32_t>(ri),
            tail_n ? kNoId : last_cap_id,
            req.first + req.count - 1u,
        };
    }
    return PlanStatus::Ok;
}

template <size_t MaxWindows>
inline bool next_chunk(const SaveWindowPlanStorage<MaxWindows> &plan, uint32_t max_rows,
                       ChunkCursor &cursor, ChunkPlan &out) {
    out.slice_count = 0u;
    out.total_n = 0u;
    out.first_row = 0u;
    out.contiguous = true;
    if (!max_rows || cursor.win_idx >= plan.win_count) return false;

    while (cursor.win_idx < plan.win_count && out.total_n < max_rows &&
           out.slice_count < kMaxChunkSlices) {
        const auto &w = plan.windows[cursor.win_idx];
        const uint32_t rem = w.win_n - cursor.win_off;
        const uint32_t room = max_rows - out.total_n;
        // Keep whole windows unsplit whenever a chunk already holds earlier rows.
        if (out.total_n > 0u && rem > room) break;
        const uint32_t take = std::min(rem, room);
        const uint32_t slice_first = w.win_first + cursor.win_off;
        const bool is_win_end = (take == rem);
        if (out.slice_count == 0u) {
            out.first_row = slice_first;
        } else {
            const auto &prev = out.slices[out.slice_count - 1u];
            if (slice_first != prev.win_first + prev.win_n) out.contiguous = false;
        }
        out.slices[out.slice_count++] = ChunkSlice{
            static_cast<uint32_t>(cursor.win_idx),
            slice_first,
            take,
            out.total_n,
            is_win_end,
        };
        out.total_n += take;
        if (is_win_end) {
            ++cursor.win_idx;
            cursor.win_off = 0u;
        } else {
            cursor.win_off += take;
        }
    }
    return out.slice_count > 0u;
}

} // namespace hmrt::dspine2_save_batch
