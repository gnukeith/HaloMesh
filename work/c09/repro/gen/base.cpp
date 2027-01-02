#include "sim.hpp"
#include "dist_index.hpp"

namespace hmrt {
namespace v_base {
struct YocoPlan {
    struct Span { unsigned first, count; bool kv_only; };
    struct Spans {
        Span parts[2*(kPrefixTargets+2)]{};
        unsigned used = 0;
        const Span *begin() const { return parts; }
        const Span *end() const { return parts+used; }
        unsigned size() const { return used; }
        void add(unsigned first, unsigned stop, bool kv_only);
    };
    YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts = {});
    bool active() const { return size != 0; }
    static constexpr unsigned begin(unsigned layer, unsigned end) {
        unsigned distance = (kLayers-layer)*kWindow;
        unsigned page = end/kWindow*kWindow;
        return page > distance ? page-distance : 0;
    }
    Spans spans(unsigned layer, unsigned base, unsigned count) const;
    Spans seeds(unsigned rows) const;
    Spans seed_padding(Span block) const;
private:
    unsigned p0, endpoints[kPrefixTargets+2]{}, size = 0;
};
YocoPlan::YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts) : p0(start) {
    if (!enabled || plan.slots.size() != 1 || plan.spec_verify || plan.n_image_rows) return;
    const auto &s = plan.slots.front();
    if (s.kind != 1 || !s.total_prompt_tokens || !(s.late_flags & HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS))
        return;
    endpoints[size++] = s.total_prompt_tokens;
    for (auto end : cuts) if (end > start) endpoints[size++] = end;
    if (prefix > start) endpoints[size++] = prefix;
    // A solo text prefill has at most one emitting row.
    for (auto &r : plan.rows) {
        if (r.kind) { size = 0; return; }
        if (r.flags & 2u) {
            if (size == std::size(endpoints)) { size = 0; return; }
            endpoints[size++] = r.abs_pos+1;
        }
    }
    for (unsigned i = 1; i < size; ++i)
        for (unsigned j = i; j && endpoints[j] < endpoints[j-1]; --j)
            std::swap(endpoints[j],endpoints[j-1]);
}
} // namespace v_base
using namespace v_base;
static hm_engine_status_t index_queries_dist(Engine &e, unsigned layer, unsigned base,
        unsigned row, unsigned count, unsigned n, unsigned cr, unsigned stride,
        bool candidates, unsigned cap, const AttentionBatch *batch, unsigned slot) {
    auto &root = e.owner ? *e.owner : e;
    const auto &plan = root.plan;
    if (!e.gather_buf || e.dist_idx_buf.size() < dist_idx::kHostScratchWords)
        return HM_ENGINE_E_CAPACITY;
    if (root.cfg.world_size != dist_idx::kWorldSize || root.cfg.rank >= dist_idx::kWorldSize ||
        (cr != 1u && cr != 2u) || size_t(base) + row + count > plan.rows.size())
        return HM_ENGINE_E_PROTOCOL;
    auto stream = static_cast<hipStream_t>(e.stream);
    std::array<uint32_t, kMaxRows> lengths{};
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pos = plan.rows[base + row + i].abs_pos;
        if (pos >= HM_CONTEXT_MAX) return HM_ENGINE_E_PROTOCOL;
        const uint32_t len = (pos + 1u) / cr;
        if (len > n || len > HM_CONTEXT_MAX / cr) return HM_ENGINE_E_PROTOCOL;
        lengths[i] = len;
    }
    // Every rank validates reachable local page mappings for ALL rows, including non-owned rows.
    uint32_t local_status = 0;
    std::array<uint32_t, kMaxSeqSlots> max_len{};
    std::array<bool, kMaxSeqSlots> touched{};
    if (batch) {
        for (unsigned bi = 0; bi < batch->size; ++bi) {
            const auto &a = batch->entries[bi];
            const uint32_t lo = std::max<uint32_t>(a.row, row);
            const uint32_t hi = std::min<uint32_t>(a.row + a.count, row + count);
            if (lo >= hi) continue;
            if (a.slot >= uint32_t(kMaxSeqSlots) || !e.slot_seq[a.slot])
                return HM_ENGINE_E_PROTOCOL;
            touched[a.slot] = true;
            max_len[a.slot] = std::max(max_len[a.slot], lengths[hi - 1u - row]);
        }
    } else {
        if (slot >= uint32_t(kMaxSeqSlots) || !e.slot_seq[slot]) return HM_ENGINE_E_PROTOCOL;
        touched[slot] = true;
        max_len[slot] = lengths[count - 1u];
    }
    for (unsigned s = 0; s < uint32_t(kMaxSeqSlots); ++s) {
        if (!touched[s]) continue;
        const auto &pages = e.slot_seq[s]->pages;
        if (!dist_idx::pages_valid_for_row(pages.data(), pages.size(), e.kv_page_slot_count,
                                           max_len[s], cr))
            local_status |= dist_idx::kStatusBadPage;
    }
    const uint32_t me = root.cfg.rank;
    const uint32_t own_lo = dist_idx::boundary(count, me);
    const uint32_t own_hi = dist_idx::boundary(count, me + 1u);
    auto ctx = ctx_of(e);
    if (!local_status) {
        auto st = index_queries_chunk(e, ctx, layer, base, row + own_lo, own_hi - own_lo,
                                      n, stride, false, candidates, cap, batch, slot);
        if (st != HM_ENGINE_OK) {
            root.fabric_fatal.store(true, std::memory_order_release);
            return st;
        }
    }
    // Sync before reading sticky device_error (never cleared here) and before reusing gather_buf.
    uint32_t raw_err = 0;
    if (e.device_error &&
        hipMemcpyAsync(&raw_err, e.device_error, sizeof(raw_err), hipMemcpyDeviceToHost, stream) !=
            hipSuccess) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    bool fatal_gpu_err = false;
    local_status |= dist_idx::map_device_error(raw_err, fatal_gpu_err);
    const uint32_t n_chunks = dist_idx::chunk_count(count, candidates, kGatherBytes);
    if (!n_chunks) return HM_ENGINE_E_CAPACITY;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        dist_idx::ChunkPlan cp{};
        if (!dist_idx::build_chunk_plan(count, candidates, c, kGatherBytes, cp))
            return HM_ENGINE_E_PROTOCOL;
        const uint32_t my_rows = cp.row_count[me];
        uint32_t *tok_src = nullptr, *blk_src = nullptr;
        if (!local_status && my_rows) {
            tok_src = e.dist_idx_buf.data();
            const size_t src_off = size_t(base) + row + cp.row_lo[me];
            if (hipMemcpyAsync(tok_src, e.topk_pos + src_off * kIndexTopK,
                               size_t(my_rows) * kIndexTopK * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
            if (candidates) {
                blk_src = tok_src + size_t(my_rows) * kIndexTopK;
                if (hipMemcpyAsync(blk_src, e.cand_ids + src_off * kCandidateBlocks,
                                   size_t(my_rows) * kCandidateBlocks * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    root.fabric_fatal.store(true, std::memory_order_release);
                    return HM_ENGINE_E_HIP;
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
        }
        auto *local_frame = reinterpret_cast<uint32_t *>(e.gather_buf + cp.byte_offsets[me]);
        if (!dist_idx::pack_frame(candidates, local_status, my_rows, tok_src, blk_src,
                                  local_frame, cp.byte_lengths[me] / sizeof(uint32_t)))
            return HM_ENGINE_E_PROTOCOL;
        auto st = allgather_index_chunk(e, cp.byte_offsets, cp.byte_lengths, e.gather_buf);
        if (st != HM_ENGINE_OK) return st;
        dist_idx::PeerOut peers[2]{};
        for (unsigned p = 0; p < 2u; ++p) {
            uint32_t *slot_ptr = e.dist_idx_buf.data() + size_t(p) * dist_idx::kPeerSlotWords;
            peers[p].tokens = slot_ptr;
            peers[p].blocks = candidates ? slot_ptr + size_t(dist_idx::per_rank_cap(true)) * kIndexTopK
                                         : nullptr;
        }
        const uint32_t gstat = dist_idx::validate_chunk_frames(
            candidates, me, lengths.data(), cp, e.gather_buf, kGatherBytes, peers);
        if (gstat) {
            std::fprintf(stderr,
                         "halomesh_runtime: dist_index failed layer=%u chunk=%u/%u status=0x%x "
                         "local=0x%x raw_err=%u\n",
                         layer, c, n_chunks, gstat, local_status, raw_err);
            if (fatal_gpu_err || (gstat & dist_idx::kStatusProtocol))
                root.fabric_fatal.store(true, std::memory_order_release);
            return HM_ENGINE_E_HIP;
        }
        for (unsigned p = 0; p < 2u; ++p) {
            if (!peers[p].row_count) continue;
            const size_t dst_off = size_t(base) + row + peers[p].row_lo;
            if (hipMemcpyAsync(e.topk_pos + dst_off * kIndexTopK, peers[p].tokens,
                               size_t(peers[p].row_count) * kIndexTopK * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                (candidates &&
                 hipMemcpyAsync(e.cand_ids + dst_off * kCandidateBlocks, peers[p].blocks,
                                size_t(peers[p].row_count) * kCandidateBlocks * sizeof(uint32_t),
                                hipMemcpyHostToDevice, stream) != hipSuccess)) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
        }
        if (c + 1u < n_chunks && hipStreamSynchronize(stream) != hipSuccess) {
            root.fabric_fatal.store(true, std::memory_order_release);
            return HM_ENGINE_E_HIP;
        }
    }
    return HM_ENGINE_OK;
}
} // namespace hmrt

hm_engine_status_t run_variant(Engine &e, unsigned layer, unsigned base,
                            unsigned row, unsigned count, unsigned n, unsigned cr,
                            unsigned stride, bool candidates, unsigned cap,
                            const AttentionBatch *batch, unsigned slot,
                            const void *yoco) {
    return hmrt::index_queries_dist(e, layer, base, row, count, n, cr, stride,
                                    candidates, cap, batch, slot);
}
void *make_plan_variant(const StepPlan &plan, unsigned start, unsigned prefix,
                        bool enabled) {
    PrefixCuts cuts{};
    return new hmrt::v_base::YocoPlan(plan, start, prefix, enabled, cuts);
}
bool late_dead_variant(const void *p, unsigned row, unsigned count) {
    return false;  // this variant has no late_dead
}
size_t kHostScratchWords_variant() { return hmrt::dist_idx::kHostScratchWords; }
uint32_t kPad_variant() { return hmrt::dist_idx::kPad; }
uint32_t boundary_variant(uint32_t rows, uint32_t i) {
    return hmrt::dist_idx::boundary(rows, i);
}
