
namespace hmrt::ops {
inline SplitKvPlan observe(uint64_t &batch_rows, uint64_t &split_rows, const SplitKvRequest &q) {
    SplitKvPlan plan{};
    if (q.distributed || q.selected || !q.prefill || !q.scratch_aligned) return plan;
    if (q.cr != 2 || q.count < 2 || q.count > kAttnBatchRows || q.p0 > HM_CONTEXT_MAX - q.count)
        return plan;
    const uint32_t w_end = q.p0 + q.count - 1;
    const uint32_t w_start = q.p0 >= uint32_t(kWindow - 1) ? q.p0 - uint32_t(kWindow - 1) : 0;
    const uint32_t win_span = w_end - w_start + 1;
    const uint32_t n_run = (w_end + 1) / 2;
    plan.layout = split_kv_layout(win_span, n_run);
    if (!plan.layout.usable()) return plan;
    batch_rows = split_kv_batch_rows(q.p0, q.count, q.cr);
    split_rows = uint64_t(win_span) + n_run;
    plan.use = split_rows * kSplitMinGain <= batch_rows;
    return plan;
}
}
namespace {
hm_engine_status_t caller(const Lane &e, std::span<const Run> runs, const void *reserved,
                          bool force_multi, unsigned &planned, ops::SplitKvPlan &result,
                          int layer = 14, bool stable = false) {
    constexpr unsigned base = 0;
    bool graph = reserved != nullptr;
    int cr = compress_ratio(layer);
    [[maybe_unused]] bool idx_src = is_index_source(layer);
    AttentionBatch batch{};
    // The multi-run descriptor and its rollback journal start at step row zero.
    bool multi = !graph && !base && runs.size() > 1;
    if (multi) {
        std::bitset<kMaxSeqSlots> seen;
        for (const auto &run : runs) {
            if (unsigned(run.seqslot) >= kMaxSeqSlots) return HM_ENGINE_E_PROTOCOL;
            if (seen[run.seqslot]) return HM_ENGINE_E_PROTOCOL;
            seen.set(run.seqslot);
            if (e.slot_seq[run.seqslot]->captures.size > 1 || !batch.append(run,cr)) {
                multi = false;
                break;
            }
        }
    }
    if (force_multi) multi = true;
    if (!multi) for (const Run &run : runs) {
        int slot = run.seqslot;
        uint32_t p0 = run.p0;
        uint32_t cnt = run.count;
        (void)slot;
        uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
        uint32_t w_end = p0 + cnt - 1;
        if (graph) {

            continue;
        }
        uint32_t n_run = cr > 0 ? (w_end + 1) / uint32_t(cr) : 0;
        uint32_t win_span = w_end - w_start + 1;
        uint32_t total_width = win_span + n_run;
        if (cnt > 1 && cnt <= kAttnBatchRows && total_width <= kSoloKvWidth &&
            (total_width <= 2*kAttnBatchRows || (stable && n_run <= cnt*kIndexTopK))) {
        } else if (cnt > 1) {
            // With a short query at long context, cache only selected rows.
            // Per-batch window spans are bounded by rows+127, even for a tail.
            const bool selected = stable && cnt*(kWindow+kIndexTopK) <= kSoloKvWidth;
            const auto &root = e.owner ? *e.owner : e;
            const uint32_t cr_u = cr > 0 ? uint32_t(cr) : 0u;
            const bool is_prefill = root.plan.slots[run.slot_index].kind == 1;
            ops::SplitKvRequest split_request{};
            split_request.p0 = p0;
            split_request.count = cnt;
            split_request.cr = cr_u;
            split_request.prefill = is_prefill;
            split_request.selected = selected;
            // Same predicate as index_queries: do not split a run whose index
            // scoring uses the distributed path, including on the root engine.
            split_request.distributed = idx_src && cr_u != 0u && dist_idx::eligible(
                e.dist_index, root.cfg.world_size, root.cfg.rank, cnt, (p0 + cnt) / cr_u,
                layer > kCandidateLayer, graph || root.cp_capture(), is_prefill);
            split_request.scratch_aligned = !(reinterpret_cast<uintptr_t>(e.tmp_bf16) & 3u);
            const ops::SplitKvPlan split = ops::split_kv_plan(split_request);
            ++planned;
            result = split;
            return HM_ENGINE_OK;
        }
    }
    return HM_ENGINE_OK;
}
void k_attn_kv_split_build(const uint8_t *win, uint32_t win_span, const uint8_t *pages,
        const uint32_t *table, uint32_t page_count, uint32_t source, uint32_t dense,
        uint32_t overflow, uint16_t *kv, int32_t *idx, uint16_t *kv_hi, int32_t *idx_hi,
        unsigned *err) {
    CHECK(blockIdx.x <= win_span + dense + overflow);
    uint32_t row = blockIdx.x;
    if (row < win_span) {
        unpack_window_row(win + size_t(row) * kWindowBytes, kv + size_t(row) * kHeadDim,
                          threadIdx.x, err);
        if (threadIdx.x == 0) idx[row] = int32_t(row);
        return;
    }
    uint32_t j = row - win_span;
    if (j < dense) {
        gather_latent(pages, table, page_count, source, j, kv + size_t(row) * kHeadDim, idx + row,
                      row, err, true);
        return;
    }
    uint32_t o = j - dense;
    if (o >= overflow) return;
    gather_latent(pages, table, page_count, source, dense + o, kv_hi + size_t(o) * kHeadDim,
                  idx_hi + o, win_span + dense + o, err, true);
}
}
