hm_engine_status_t through_pack(Engine &e, const Dspine2Batch &batch, bool greedy, uint64_t step) {
    const uint32_t bs=batch.size, rows=batch.rows(), active_streams=bs;
    hm_engine_status_t st=HM_ENGINE_OK;
    Dspine2DraftBudget *budget=nullptr;
    uint32_t max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) max_count = std::max(max_count, batch.slots[b].count);

    const uint32_t k_cand = kDspine2Pass1TopK;
    // Pass-1 consumers (prefix length stopping, candidate packing, and slot-0 selection
    // with Rank-0 agreement) do not require global sorted output; keep exact winner-set
    // and (val desc, id asc) boundary tie-breaking inside dspine2_merge_topk(..., false).
    // Rows at depth >= max_count are received on the unchanged wire but never read: skip.
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true,
                                max_count);
    if (st != HM_ENGINE_OK) return st;

    // Slot 0 selection directly from Pass-1 (tail_protect_slot0 = true).
    // Sampled mode determines per-slot lengths purely from Pass-1 prefix logits before
    // any random draw so target verification shape M(h) is 100% independent of sampled tokens.
    // All 3 ranks adopt Rank 0's stopping decision via inline RDMA agreement so host libm
    // ULP differences can never diverge collective control flow or compacted plans.
    // Scale min_cum_prob with total active decode streams using the concave MoE Dinkelbach ratio.
    const uint32_t dinkelbach_streams =
        active_streams ? active_streams : (budget && budget->active_streams ? budget->active_streams : bs);
    const double min_cum_prob =
        dspine2_stream_min_cum_prob(double(e.dspine2_min_cum_prob), dinkelbach_streams);
    uint8_t target_k[kDspine2Slots]{};
    for (uint32_t b = 0; b < bs; ++b) target_k[b] = uint8_t(batch.slots[b].count);
    if (!greedy && min_cum_prob > 0.0) {
        hm_engine_status_t p1_st = dspine2_pass1_prefix_lengths(
            e, batch, e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, k_cand,
            min_cum_prob, target_k);
        uint8_t agreed_k[kDspine2Slots]{};
        st = dspine2_agree_error_and_payload(e, p1_st, target_k, kDspine2Slots, agreed_k);
        if (st != HM_ENGINE_OK) return st;
        if (e.fabric.connected) {
            for (uint32_t b = 0; b < bs; ++b) {
                if (agreed_k[b] < 1u || agreed_k[b] > batch.slots[b].count)
                    return HM_ENGINE_E_PROTOCOL;
                target_k[b] = agreed_k[b];
            }
        }
    }

    uint32_t eff_max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) eff_max_count = std::max<uint32_t>(eff_max_count, target_k[b]);

    double cum_prob[kDspine2Slots]{};
    double step_probs[kDspine2Slots]{};
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        cum_prob[b] = 1.0;
        step_probs[b] = 1.0;
        if (1u < target_k[b]) active_mask |= (1u << b);
    }

    struct StepAgree {
        uint32_t active_mask;
        uint32_t toks[kDspine2Slots];
    };
    static_assert(sizeof(uint32_t) + sizeof(StepAgree) <= 96u);

    Dspine2PrevToks prev_toks{};
    StepAgree local_agree{};
    hm_engine_status_t sel0_st = HM_ENGINE_OK;
    for (uint32_t b = 0; b < bs; ++b) {
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        seq.pending_q_sparse.clear();
        if (!greedy) seq.pending_q_sparse.resize(target_k[b]);
        const size_t s0_off = size_t(b) * kDspine2Block * k_cand;
        uint32_t tok0 = 0;
        double p0 = 1.0;
        st = dspine2_select_token(e, seq, e.dspine2_merged_ids_pin + s0_off,
                                  e.dspine2_merged_vals_pin + s0_off, k_cand, greedy, step, 0,
                                  greedy ? nullptr : &seq.pending_q_sparse[0], &tok0,
                                  (greedy && min_cum_prob > 0.0) ? &p0 : nullptr);
        if (st != HM_ENGINE_OK) {
            sel0_st = st;
            break;
        }
        local_agree.toks[b] = tok0;
        seq.pending_draft_count = 1;
        seq.pending_q_deterministic = greedy;
        step_probs[b] = p0;
    }
    if (greedy && min_cum_prob > 0.0 && sel0_st == HM_ENGINE_OK)
        dspine2_update_greedy_active(bs, batch, 0u, step_probs, min_cum_prob, cum_prob,
                                     active_mask);
    local_agree.active_mask = active_mask;
    StepAgree agreed = local_agree;
    st = dspine2_agree_error_and_payload(e, sel0_st, &local_agree, sizeof(local_agree), &agreed);
    if (st != HM_ENGINE_OK) return st;
    {
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if (1u < target_k[b]) allowed |= (1u << b);
        if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
        active_mask = agreed.active_mask;
        for (uint32_t b = 0; b < bs; ++b) {
            if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            prev_toks.tok[b] = agreed.toks[b];
            seq.pending_drafts[0] = agreed.toks[b];
        }
    }

    auto finish_hybrid = [&]() -> hm_engine_status_t {
        if (!budget) return dspine2_hybrid_suffix_extend(e, batch, greedy, nullptr);
        uint32_t old_group_rows = 0, cur_rows = 0;
        Dspine2HybridBudget hb{};
        hb.has_slot_max_drafts = budget->has_slot_limits;
        for (uint32_t b = 0; b < bs; ++b) {
            const auto slot_idx = batch.slots[b].slot;
            const auto &seq = *e.slot_seq[slot_idx];
            if (seq.pending_draft_count > batch.slots[b].count ||
                batch.slots[b].count > kDspine2Block ||
                (budget->has_slot_limits && slot_idx >= kMaxSeqSlots))
                return HM_ENGINE_E_PROTOCOL;
            old_group_rows += 1u + batch.slots[b].count;
            cur_rows += 1u + seq.pending_draft_count;
            if (budget->has_slot_limits) hb.slot_max_drafts[b] = budget->slot_max_drafts[slot_idx];
        }
        const uint32_t freed = old_group_rows - cur_rows;
        const uint32_t committed = budget->hybrid_used + cur_rows + budget->hybrid_reserved;
        hb.global_room = budget->global_room + freed;
        hb.hybrid_room =
            committed < kDspine2HybridMaxRows ? kDspine2HybridMaxRows - committed : 0u;
        const hm_engine_status_t hst = dspine2_hybrid_suffix_extend(e, batch, greedy, &hb);
        if (hst != HM_ENGINE_OK) return hst;
        uint32_t new_group_rows = 0;
        for (uint32_t b = 0; b < bs; ++b)
            new_group_rows += 1u + e.slot_seq[batch.slots[b].slot]->pending_draft_count;
        if (new_group_rows > budget->global_room + old_group_rows) return HM_ENGINE_E_PROTOCOL;
        budget->global_room = (budget->global_room + old_group_rows) - new_group_rows;
        budget->hybrid_used += new_group_rows;
        return HM_ENGINE_OK;
    };

    if (eff_max_count <= 1u || !active_mask) return finish_hybrid();

    if (eff_max_count > kDspine2Block) return HM_ENGINE_E_PROTOCOL;
    const size_t tail_id_count = size_t(eff_max_count - 1u) * bs * k_cand;
    if (tail_id_count > kDspine2MaxTail || size_t(bs) * k_cand > kDspine2MaxScores)
        return HM_ENGINE_E_CAPACITY;
    static_assert(kDspine2Pass1TopK <= 1024u && kDspine2Slots <= 16u);
    constexpr uint32_t kMaxF32ReduceElems = uint32_t(kRdmaMaxPayload / 4u);
    const bool compact_cand =
        e.rdma_zero_copy && !e.pipe && bs <= kDspine2Slots && k_cand == kDspine2Pass1TopK &&
        (((bs * k_cand) + 31u) & ~31u) <= kMaxF32ReduceElems &&
        e.w.head_rows <= 65536u && e.w.head_off <= uint32_t(kVocab) &&
        e.w.head_rows <= uint32_t(kVocab) - e.w.head_off;
    std::array<uint32_t, kDspine2Block> step_compact_off{}, step_compact_cnt{};
    std::array<bool, kDspine2Block> step_has_invalid{};
    uint32_t compact_total = 0;
    // Bulk-upload active tail candidate-ID rows once from pinned coherent staging.
    for (uint32_t j = 1u; j < eff_max_count; ++j) {
        step_compact_off[j - 1u] = compact_total;
        for (uint32_t b = 0; b < bs; ++b) {
            const size_t src_off = (size_t(b) * kDspine2Block + j) * k_cand;
            const size_t dst_off = (size_t(j - 1u) * bs + b) * k_cand;
            const uint32_t *ids = e.dspine2_merged_ids_pin + src_off;
            std::memcpy(e.dspine2_step_ids_pin + dst_off, ids, k_cand * sizeof(uint32_t));
            if (compact_cand && j < target_k[b]) {
                for (uint32_t c = 0; c < k_cand; ++c) {
                    const uint32_t gid = ids[c];
                    if (gid >= uint32_t(kVocab)) {
                        step_has_invalid[j - 1u] = true;
                    } else if (gid >= e.w.head_off && gid < e.w.head_off + e.w.head_rows) {
                        e.dspine2_compact_ids_pin[compact_total++] =
                            (gid - e.w.head_off) | (c << 16) | (b << 26);
                    }
                }
            }
        }
        step_compact_cnt[j - 1u] = compact_total - step_compact_off[j - 1u];
    }
    for(unsigned i=0;i<bs;++i) CHECK(prev_toks.tok[i]==e.slot_seq[batch.slots[i].slot]->pending_drafts[0]);
    pack_count = compact_total;
    tail_count = tail_id_count;
    mask_after = active_mask;
    return HM_ENGINE_OK;
}
