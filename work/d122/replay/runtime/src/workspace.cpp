#include "runtime_internal.hpp"

namespace hmrt {

// A dry run computes exactly the same offsets as binding a hipMalloc arena.
// Persistent tensors use absolute step rows. Projection scratch starts at
// local row zero in each lane. Only non-sliceable scratch gets a second copy.
bool UnpackedRows::update(unsigned next, unsigned seq, unsigned pos, unsigned rows) {
    bool same = next == layer+1 && !is_index_source(next) && next > 2 &&
                slot == seq && start == pos && count == rows;
    *this = {next,seq,pos,rows};
    return same;
}

WorkspaceBytes workspace_layout(Engine &e) {
    constexpr size_t rows = kMaxRows;
    const bool dual = e.pingpong;
    const bool dfly = bool(e.w.dfly);
    const bool dspine2 = bool(e.w.dspine2);
    const bool ext = dfly || dspine2;
    WorkspaceBytes size{};
    auto pad = [](size_t bytes) { return (bytes+255)&~size_t(255); };
    auto region = [&]<class T>(T *Engine::*member, size_t bytes, size_t shift = 0) {
        if (e.ws) {
            auto *base = e.ws+size.arena;
            e.*member = bytes ? reinterpret_cast<T *>(base) : nullptr;
            if (dual && e.lane_b)
                e.lane_b.get()->*member = bytes ? reinterpret_cast<T *>(base+shift) : nullptr;
        }
        size.arena += pad(bytes);
    };
    auto sliced = [&](auto member, size_t stride) {
        region(member,rows*stride,kAttnBatchRows*stride);
    };
    auto scratch = [&](auto member, size_t bytes) {
        const size_t one = pad(bytes);
        region(member,dual ? 2*one : one,one);
        if (dual) size.private_lane += one;
    };
    const size_t grouped = hm_moe_grouped_scratch_bytes(kMoeGroupedMaxRows,kHidden,kMoeInter/3,kExperts);
    const size_t target = hm_moe_decode_dedup_scratch_bytes(
        kDedupChunkRows,kHidden,kMoeInter/3,kExperts,kTopK);
    const size_t draft = hm_moe_decode_dedup_scratch_bytes(
        kDedupChunkRows,kHidden,kMoeInter/3,kMtpExperts,kMtpTopK);
    if (!grouped || !target || !draft) return {};
    // One full 4,096-row single-read MoE scratch per lane. The second copy is
    // allocated only when the ping-pong lanes can run concurrently.
    size.grouped = pad(grouped);
    region(&Engine::h_bf16,rows*kHcDim*2);
    region(&Engine::h_bf16_b,rows*kHcDim*2);
    region(&Engine::x_norm,rows*kHidden*2);
    region(&Engine::attn_out_x,rows*kHidden*2);
    region(&Engine::ffn_out_x,rows*kHidden*2);
    sliced(&Engine::kv_full,kKVDim*2);
    sliced(&Engine::qr_full,kQLora*2);
    sliced(&Engine::q_buf,24*kHeadDim*2);
    sliced(&Engine::attn_packed,24*kWindowBytes);
    sliced(&Engine::packed_qkv,kWindowBytes);
    scratch(&Engine::window_tmp,(kAttnBatchRows+kWindow)*kWindowBytes);
    region(&Engine::topk_pos,rows*kIndexTopK*4);
    region(&Engine::cand_ids,rows*kCandidateBlocks*4);
    region(&Engine::main_hidden,
           dfly ? 0 : rows * (dspine2 ? kDspine2AuxLayers : kMtpLayers) * kHidden * 2);
    region(&Engine::img_embed,rows*kHidden*2);
    sliced(&Engine::hc_mix,24*4);
    region(&Engine::hc_attn24,rows*24*4);
    region(&Engine::hc_ffn24,rows*24*4);
    region(&Engine::pre_mix,rows*4*4);
    sliced(&Engine::gate_ids,6*4);
    sliced(&Engine::gate_routes,6*4);
    sliced(&Engine::gate_logits,kExperts*4);
    sliced(&Engine::moe_f32,kHidden*4);
    scratch(&Engine::moe_groups,1u<<20);
    region(&Engine::moe_grouped_scratch,dual ? 2*size.grouped : size.grouped,
           dual ? size.grouped : 0);
    scratch(&Engine::moe_dedup_scratch,std::max(target,draft));
    scratch(&Engine::moe_counts,kExperts*4);
    scratch(&Engine::moe_offsets,(kExperts+1)*4);
    scratch(&Engine::moe_jobs,kMoeGroupedMaxRows*kTopK*4);
    sliced(&Engine::index_q_packed,32*68);
    sliced(&Engine::index_weights,32*4);
    sliced(&Engine::index_lengths,4);
    scratch(&Engine::index_logits,kIndexLogitsBytes);
    sliced(&Engine::index_q_bf16,4096*2);
    scratch(&Engine::coll_f32,4u<<20);
    scratch(&Engine::tmp_f32,kTmpF32Bytes);
    scratch(&Engine::tmp_bf16,kTmpBf16Bytes);
    scratch(&Engine::tmp_u32,256u<<10);
    region(&Engine::row_pos_dev,rows*4);
    region(&Engine::decode,sizeof(DecodeState));
    region(&Engine::row_token_dev,rows*4);
    region(&Engine::row_embed_row_dev,rows*4);
    region(&Engine::row_kind_dev,rows);
    region(&Engine::row_mask_dev,rows);
    static_assert(kAttnBatchWidth >= 2*kSoloKvWidth);
    region(&Engine::attn_kv,kAttnKvBytes,kSoloKvWidth*kHeadDim*2);
    region(&Engine::attn_idx,kAttnIdxBytes,kSoloKvWidth*4);
    scratch(&Engine::attn_idx_batch,kAttnIdxBatchBytes);
    scratch(&Engine::seq_page_table_tmp,kSeqPageTableTmpBytes);
    sliced(&Engine::comp_in,kKVDim*2);
    sliced(&Engine::comp_latent,kKVDim*2);
    sliced(&Engine::comp_key,kIndexDim*2);
    sliced(&Engine::comp_kv_f32,kKVDim*4);
    sliced(&Engine::comp_gate_f32,kKVDim*4);
    sliced(&Engine::comp_kv_pairs,kKVDim*4);
    sliced(&Engine::comp_gate_pairs,kKVDim*4);
    sliced(&Engine::group_start_dev,4);
    sliced(&Engine::group_last_dev,4);
    scratch(&Engine::hc_counters,256);
    scratch(&Engine::eng_embed,kEngramEmbedBytes);
#if HM_ENGRAM_OPERAND_ARM
    scratch(&Engine::eng_operand,kEngramOperandBytes);
    scratch(&Engine::eng_operand_scale,kEngramOperandScaleBytes);
#endif
    scratch(&Engine::eng_kv_bf16,kEngramKvBytes);
    scratch(&Engine::eng_embed_all,e.engram_allgather_embed ? kEngramEmbedAllBytes : 0);
    scratch(&Engine::eng_partial_f32,e.engram_allgather_embed ? kEngramPartialF32Bytes : 0);
    constexpr size_t biases = kLayers*kExperts+kMtpLayers*kMtpExperts;
    region(&Engine::gate_bias_buf,biases*4);
    region(&Engine::gate_bias_vl_buf,biases*4);
    region(&Engine::window_ring,kMaxSeqSlots*kSpecSnapWinBytes);
    region(&Engine::mtp_ring,ext ? 0 : size_t(kMaxSeqSlots)*kMtpStages*kWindow*kKVDim*2);
    region(&Engine::dfly_hidden,ext ? kMaxSeqSlots*kHidden*2 : 0);
    region(&Engine::dfly_picks,ext ? kMaxSeqSlots*3*kIndexTopK*4 : 0);
    region(&Engine::dfly_topk_save,ext ? kSpecCompMaxRows*3*kIndexTopK*4 : 0);
    region(&Engine::page_table_dev,size_t(kMaxSeqSlots)*kPageTableStride*4);
    region(&Engine::comp_state,kMaxSeqSlots*kSpecSnapCompBytes);
    region(&Engine::dfly_window,ext ? kMaxSeqSlots*kDflyWindowBytes : 0);
    region(&Engine::dfly_staged,dfly ? 3*rows*kKVDim*2 : 0);
    region(&Engine::dspine2_u_state,
           dspine2 ? size_t(kDspine2Slots)*kDspine2Block*kDspine2SpineDim*sizeof(float) : 0);
    region(&Engine::dspine2_cand_ids,
           dspine2 ? size_t(kDspine2Slots)*kDspine2Block*kDspine2Pass1TopK*sizeof(uint32_t) : 0);
    region(&Engine::dspine2_cand_vals,
           dspine2 ? size_t(kDspine2Slots)*kDspine2Block*kDspine2Pass1TopK*sizeof(float) : 0);
    const size_t tail_inter = dspine2 ? size_t(e.w.dspine2->tail_gate_proj.rows) : 0;
    region(&Engine::dspine2_tail_gh,
           dspine2 ? size_t(kDspine2Slots)*(kDspine2Block-1)*tail_inter*2 : 0);
    region(&Engine::dspine2_tail_uh,
           dspine2 ? size_t(kDspine2Slots)*(kDspine2Block-1)*tail_inter*2 : 0);
    region(&Engine::dspine2_tail_rms,
           dspine2 ? size_t(kDspine2Slots)*(kDspine2Block-1)*sizeof(float) : 0);
    region(&Engine::dspine2_swa_tmp,
           dspine2 ? size_t(3)*kWindow*kKVDim*2 : 0);
    region(&Engine::spec_snap,kSpecSnapBytes);
    region(&Engine::spec_q_logits,kSpecQLogitsBytes);
    const size_t pages = std::min<uint64_t>(HM_KV_PAGE_SLOTS,e.cfg.kv_pool_bytes/HM_KV_PAGE_BYTES);
    const size_t global = ext ? std::min<size_t>(e.dfly_kv_page_cap,pages) : 0;
    region(&Engine::dfly_global_kv,global*kWindow*kKVDim*2);
    region(&Engine::prefix_storage,kPrefixSlots*prefix_bytes(ext));
    size.pages = (pages+unsigned(e.hip_graphs))*HM_KV_PAGE_BYTES;
    auto descriptors = [&](const auto &layers) {
        for (const auto &l : layers)
            size.experts += l.experts.size()*sizeof(hm_expert)+l.experts_u2.size()*sizeof(hm_expert_u2);
    };
    descriptors(e.w.layers);
    if (dfly) descriptors(e.w.dfly->layers);
    if (dspine2) descriptors(e.w.dspine2->layers);
    size.staging = rows*kTopK*4*4 + 2*kLayers*sizeof(AttentionBatch) + kMaxRows*2*4 +
                   kEngramLandingBytes + kGatherBytes*(1+unsigned(dual)) +
                   (dual ? 4096 : 0) + (e.gpu_spin_sync && e.rdma_zero_copy ? 4096 : 0);
    if (e.cp_graph) {
        // Engram waits only have a completion signal. Each reduction has three.
        size.signals = (3*kCpOps-2*std::size(kEngramLayers))*sizeof(uint64_t);
        size.staging += kCpOps*sizeof(CpBuffers);
    }
    if (e.ws) {
        for (auto *lane : {&e,e.lane_b.get()}) {
            if (!lane) continue;
            lane->hc_partial = lane->tmp_f32;
            lane->index_scratch = reinterpret_cast<uint32_t *>(lane->tmp_bf16);
            lane->tmp_f32_bytes = kTmpF32Bytes;
            lane->tmp_bf16_bytes = kTmpBf16Bytes;
            lane->tmp_u32_bytes = 256u<<10;
            lane->moe_dedup_bytes = std::max(target,draft);
            lane->moe_grouped_scratch_bytes = size.grouped;
            lane->dfly_kv_page_cap = global;
            lane->kv_page_slot_count = pages;
        }
    }
    return size;
}

} // namespace hmrt
