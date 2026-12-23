#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>

namespace hmrt {

static constexpr uint32_t kPlanMagic = 0x484D5032u;
static constexpr uint32_t kCmdReady = 0x484D5244u;
static constexpr uint32_t kCmdHeartbeat = 0x484D4842u;
static constexpr uint32_t kCmdStep = 0x484D5354u;
static constexpr uint32_t kCmdShutdown = 0x484D5344u;
static constexpr uint64_t kCmdTimeoutNs = 5000000000ULL; /* 5 s liveness timeout */

static hm_engine_status_t exchange_cmd(Engine &e, uint32_t cmd, uint32_t arg1, uint32_t arg2,
                                       uint32_t *out_cmd, uint32_t *out_arg1, uint32_t *out_arg2) {
    hm_rdma_inline_exchange_t ex{};
    uint32_t words[3] = {cmd, arg1, arg2};
    ex.length = sizeof(words);
    std::memcpy(ex.local, words, sizeof(words));
    hm_engine_status_t st = exchange_inline(e, ex, kCmdTimeoutNs);
    if (st != HM_ENGINE_OK) return st;
    if (e.cfg.rank == 0) {
        if (out_cmd) *out_cmd = cmd;
        if (out_arg1) *out_arg1 = arg1;
        if (out_arg2) *out_arg2 = arg2;
        return HM_ENGINE_OK;
    }
    int r0_link = e.fabric.peer_link[0];
    if (r0_link < 0 || r0_link >= 2) return HM_ENGINE_E_RDMA;
    uint32_t rw[3] = {};
    std::memcpy(rw, ex.peer[r0_link], sizeof(rw));
    if (out_cmd) *out_cmd = rw[0];
    if (out_arg1) *out_arg1 = rw[1];
    if (out_arg2) *out_arg2 = rw[2];
    return HM_ENGINE_OK;
}

hm_engine_status_t DecodeGraph::begin(void *stream) {
    if (!stream || exec) return HM_ENGINE_E_PROTOCOL;
    return hipStreamBeginCapture(static_cast<hipStream_t>(stream),hipStreamCaptureModeThreadLocal)
        == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

hm_engine_status_t DecodeGraph::end(void *stream, hm_engine_status_t status) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t instance = nullptr;
    auto result = hipStreamEndCapture(static_cast<hipStream_t>(stream), &graph);
    if (status == HM_ENGINE_OK && (result != hipSuccess || !graph ||
        hipGraphInstantiate(&instance, graph, nullptr, nullptr, 0) != hipSuccess))
        status = HM_ENGINE_E_HIP;
    if (graph && hipGraphDestroy(graph) != hipSuccess) status = HM_ENGINE_E_HIP;
    if (status != HM_ENGINE_OK) {
        if (instance) hipGraphExecDestroy(instance);
        return status;
    }
    exec = instance;
    return HM_ENGINE_OK;
}

hm_engine_status_t DecodeGraph::replay(void *stream) {
    if (!stream || !exec) return HM_ENGINE_E_PROTOCOL;
    return hipGraphLaunch(static_cast<hipGraphExec_t>(exec),static_cast<hipStream_t>(stream))
        == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

void DecodeGraph::reset() {
    if (exec) hipGraphExecDestroy(static_cast<hipGraphExec_t>(exec));
    exec = tx = nullptr;
}

void workspace_free(Engine &e) {
    e.prefetch.stop();
    stop_prefill_worker(e);
    if (e.stream) hipStreamSynchronize(static_cast<hipStream_t>(e.stream));
    for (auto &graph : e.graphs) graph.reset();
    e.graphs.clear();
    std::fill_n(e.warmed,std::size(kDecodeRows),false);
    e.decode = nullptr;
    if (e.produced) hipEventDestroy(static_cast<hipEvent_t>(e.produced));
    if (e.consumed) hipEventDestroy(static_cast<hipEvent_t>(e.consumed));
    e.produced = e.consumed = nullptr;
    if (!e.seqs.empty()) {
        std::vector<SeqState *> all;
        for (auto &kv : e.seqs) all.push_back(kv.second);
        e.seqs.clear();
        for (SeqState *s : all) delete s;
    }
    if (e.experts_dev) { hipFree(e.experts_dev); e.experts_dev = nullptr; }
    if (e.ws) { hipFree(e.ws); e.ws = nullptr; }
    e.ws_bytes = 0;
    e.dfly_global_kv = nullptr;
    e.prefix_storage = nullptr;
    e.pending_prefix.clear();
    for (auto &cp : e.prefixes) cp = {};
    if (e.host_gate_ids) { hipHostFree(e.host_gate_ids); e.host_gate_ids = nullptr; }
    if (e.host_gate_routes) { hipHostFree(e.host_gate_routes); e.host_gate_routes = nullptr; }
    if (e.host_job_rows) { hipHostFree(e.host_job_rows); e.host_job_rows = nullptr; }
    if (e.host_job_routes) { hipHostFree(e.host_job_routes); e.host_job_routes = nullptr; }
    if (e.gpu_sync_flag) { hipHostFree(e.gpu_sync_flag); e.gpu_sync_flag = nullptr; }
    if (e.arg_host_buf) { hipHostFree(e.arg_host_buf); e.arg_host_buf = nullptr; }
    if (e.kv_pages) { hipFree(e.kv_pages); e.kv_pages = nullptr; }
    if (e.vision_scratch) { hipFree(e.vision_scratch); e.vision_scratch = nullptr; }
    if (e.device_error_mapped) {
        if (e.device_error_host) hipHostFree(e.device_error_host);
        e.device_error_host = nullptr;
        e.device_error = nullptr;
        e.device_error_mapped = false;
    } else if (e.device_error) {
        hipFree(e.device_error);
        e.device_error = nullptr;
    }
    if (e.stream) { hipStreamDestroy(static_cast<hipStream_t>(e.stream)); e.stream = nullptr; }
    if (e.engram_token_map) { delete[] e.engram_token_map; e.engram_token_map = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (e.eng_tier1[i]) { hm_engram_cache_destroy(e.eng_tier1[i]); e.eng_tier1[i] = nullptr; }
        if (e.eng_tier0[i]) { hm_engram_tier0_destroy(e.eng_tier0[i]); e.eng_tier0[i] = nullptr; }
        if (e.eng_reader[i]) { hm_engram_reader_close(e.eng_reader[i]); e.eng_reader[i] = nullptr; }
    }
    if (e.w.vision_full_dev) { hipFree(e.w.vision_full_dev); e.w.vision_full_dev = nullptr; }
    if (e.w.patch_w_padded) { hipFree(e.w.patch_w_padded); e.w.patch_w_padded = nullptr; }
    if (e.w.image_start_full) {
        hipFree(const_cast<uint16_t *>(e.w.image_start_full));
        e.w.image_start_full = e.w.image_end_full = e.w.image_newline_full = nullptr;
    }
    ModelWeights &w = e.w;
    if (w.arena_host) {
        if (w.arena_host_malloc) hipHostFree(w.arena_host);
        else {
            if (w.arena_registered) hipHostUnregister(w.arena_host);
            munmap(w.arena_host, w.arena_bytes);
        }
        w.arena_host = nullptr;
    }
    if (w.side_host) {
        if (w.side_host_malloc) hipHostFree(w.side_host);
        else {
            if (w.side_registered) hipHostUnregister(w.side_host);
            munmap(w.side_host, w.side_bytes);
        }
        w.side_host = nullptr;
    }
    w.dfly_arena.release();
    w.dfly_side.release();
    w.dfly.reset();
    w.layers.clear();
    w.tensors.clear();
    w.vision_blocks.clear();
}

hm_engine_status_t workspace_init(Engine &e) {
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return HM_ENGINE_E_HIP;
    e.stream = stream;
    hipEvent_t event;
    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;
    e.consumed = event;
    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;
    e.produced = event;
    /*
     * Keep device_error in normal device memory (MTYPE_NC, cached in GPU L2/MALL),
     * NOT hipHostMallocCoherent (MTYPE_UC). Cooperative kernels like hm_moe_persistent
     * poll device_error inside their ready-wait spin loop across 20k+ threads; uncached
     * coherent memory causes an 8.4x slowdown on Strix Halo (317 ms vs 38 ms per 40L).
     */
    e.device_error_host = nullptr;
    e.device_error_mapped = false;
    if (hipMalloc(reinterpret_cast<void **>(&e.device_error), 4) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (hipMemsetAsync(e.device_error, 0, 4, static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    // Only DFly2 passes separate BF16 shared weights. DSpark and target use a final FP8 descriptor.
    std::vector<hm_expert> flat_ex;
    auto append = [&](const auto &layer, unsigned count) {
        if (layer.experts.size() != count) return false;
        flat_ex.insert(flat_ex.end(), layer.experts.begin(), layer.experts.end());
        return true;
    };
    for (size_t i = 0; i < e.w.layers.size(); ++i)
        if (!append(e.w.layers[i], (i < kLayers ? kExperts : kMtpExperts) + 1))
            return HM_ENGINE_E_LOAD;
    if (e.w.dfly)
        for (auto &layer : e.w.dfly->layers)
            if (!append(layer, kMtpExperts)) return HM_ENGINE_E_LOAD;
    if (hipMalloc(reinterpret_cast<void **>(&e.experts_dev), flat_ex.size() * sizeof(hm_expert)) !=
        hipSuccess)
        return HM_ENGINE_E_HIP;
    if (hipMemcpy(e.experts_dev, flat_ex.data(), flat_ex.size() * sizeof(hm_expert),
                  hipMemcpyHostToDevice) != hipSuccess)
        return HM_ENGINE_E_HIP;
    auto *expert = e.experts_dev;
    for (auto &layer : e.w.layers) {
        layer.experts_dev = expert;
        expert += layer.experts.size();
    }
    if (e.w.dfly)
        for (auto &layer : e.w.dfly->layers) {
            layer.experts_dev = expert;
            expert += layer.experts.size();
        }
    int dev_id = 0, cu_count = 0;
    if (hipGetDevice(&dev_id) == hipSuccess &&
        hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, dev_id) ==
            hipSuccess &&
        cu_count > 0) {
        /* RDNA 3.5 reports WGPs (20 on Strix Halo = 40 CUs); 8 blocks/WGP = 160 blocks. */
        e.moe_coop_blocks = std::clamp<uint32_t>(uint32_t(cu_count) * 8u, 64u, 160u);
    } else {
        e.moe_coop_blocks = 64u;
    }
    const size_t rows = kMaxRows;
    enum {
        S_H, S_HB, S_XN, S_AO, S_FO, S_KV, S_QR, S_Q, S_AP, S_PQ, S_WT, S_TOPK, S_CAND,
        S_MH, S_IMG, S_HCM, S_HCA, S_HCF, S_PRE, S_GID, S_GRT, S_GL, S_MOE, S_MGRP,
        S_MGS, S_DEDUP, S_MCNT, S_MOFF, S_MJOB,
        S_IQP, S_IW, S_IL, S_ILOG, S_IQB, S_COLL, S_TF, S_TB, S_TU, S_RPOS, S_RTOK,
        S_RER, S_RK, S_RM, S_AKV, S_AIDX, S_AIB, S_SPT, S_CIN, S_CLAT, S_CKEY, S_CKF, S_CGF,
        S_CKP, S_CGP, S_GSTART, S_GLAST, S_HCCT, S_EPAY, S_EEMB, S_EKV, S_GB, S_GBV,
        S_WRING, S_MTPR, S_DH, S_DP, S_DS, S_DWIN, S_DSTAGE, S_DECODE, S_PT, S_CST, S_SNAP, S_DKV, S_PREFIX, S_N
    };
    size_t off = 0;
    std::vector<size_t> offs(S_N, 0);
    auto sz = [&](size_t bytes, int slot) {
        offs[slot] = off;
        off += (bytes + 255) & ~size_t(255);
    };
    const size_t moe_grouped_bytes =
        hm_moe_grouped_scratch_bytes(kMoeGroupedMaxRows, kHidden, kMoeInter / 3, kExperts);
    if (!moe_grouped_bytes) return HM_ENGINE_E_CAPACITY;
    sz(rows * kHcDim * 2, S_H);
    sz(rows * kHcDim * 2, S_HB);
    sz(rows * kHidden * 2, S_XN);
    sz(rows * kHidden * 2, S_AO);
    sz(rows * kHidden * 2, S_FO);
    sz(rows * kKVDim * 2, S_KV);
    sz(rows * kQLora * 2, S_QR);
    sz(rows * 24 * kHeadDim * 2, S_Q);
    sz(rows * 24 * kWindowBytes, S_AP);
    sz(rows * kWindowBytes, S_PQ);
    sz((rows + kWindow) * kWindowBytes, S_WT);
    sz(rows * kIndexTopK * 4, S_TOPK);
    sz(rows * kCandidateBlocks * 4, S_CAND);
    sz(e.w.dfly ? 0 : rows * kMtpLayers * kHidden * 2, S_MH);
    sz(rows * kHidden * 2, S_IMG);
    sz(rows * 24 * 4, S_HCM);
    sz(rows * 24 * 4, S_HCA);
    sz(rows * 24 * 4, S_HCF);
    sz(rows * 4 * 4, S_PRE);
    sz(rows * 6 * 4, S_GID);
    sz(rows * 6 * 4, S_GRT);
    sz(rows * kExperts * 4, S_GL);
    sz(rows * kHidden * 4, S_MOE);
    sz(1024 * 1024, S_MGRP);
    sz(moe_grouped_bytes, S_MGS);
    size_t target_bytes = hm_moe_decode_dedup_scratch_bytes(
        kDedupChunkRows, kHidden, kMoeInter/3, kExperts, kTopK);
    size_t draft_bytes = hm_moe_decode_dedup_scratch_bytes(
        e.w.dfly ? kDflyRows : kDedupChunkRows, kHidden, kMoeInter/3, kMtpExperts, kMtpTopK);
    if (!target_bytes || !draft_bytes) return HM_ENGINE_E_CAPACITY;
    e.moe_dedup_bytes = std::max(target_bytes, draft_bytes);
    sz(e.moe_dedup_bytes, S_DEDUP);
    sz(size_t(kExperts) * 4, S_MCNT);
    sz(size_t(kExperts + 1) * 4, S_MOFF);
    sz(size_t(kMoeGroupedMaxRows) * kTopK * 4, S_MJOB);
    sz(rows * 32 * 68, S_IQP);
    sz(rows * 32 * 4, S_IW);
    sz(rows * 4, S_IL);
    sz(e.index_logits_bytes, S_ILOG);
    sz(rows * 4096 * 2, S_IQB);
    sz(4 * 1024 * 1024, S_COLL);
    sz(kTmpF32Bytes, S_TF);
    sz(kTmpBf16Bytes, S_TB);
    sz(256 * 1024, S_TU);
    sz(rows * 4, S_RPOS);
    sz(sizeof(DecodeState), S_DECODE);
    sz(rows * 4, S_RTOK);
    sz(rows * 4, S_RER);
    sz(rows, S_RK);
    sz(rows, S_RM);
    sz(kAttnKvBytes, S_AKV);
    sz(kAttnIdxBytes, S_AIDX);
    sz(kAttnIdxBatchBytes, S_AIB);
    sz(kSeqPageTableTmpBytes, S_SPT);
    sz(rows * kKVDim * 2, S_CIN);
    sz(rows * kKVDim * 2, S_CLAT);
    sz(rows * kIndexDim * 2, S_CKEY);
    sz(rows * kKVDim * 4, S_CKF);
    sz(rows * kKVDim * 4, S_CGF);
    sz(rows * kKVDim * 4, S_CKP);
    sz(rows * kKVDim * 4, S_CGP);
    sz(rows * 4, S_GSTART);
    sz(rows * 4, S_GLAST);
    sz(256, S_HCCT);
    sz(kEngramPayloadBytes, S_EPAY);
    sz(kEngramEmbedBytes, S_EEMB);
    sz(kEngramKvBytes, S_EKV);
    constexpr size_t kTotalBias = size_t(kLayers) * kExperts + size_t(kMtpLayers) * kMtpExperts;
    sz(kTotalBias * 4, S_GB);
    sz(kTotalBias * 4, S_GBV);
    sz(size_t(kMaxSeqSlots) * kLayers * kWindow * kWindowBytes, S_WRING);
    sz(e.w.dfly ? 0 : size_t(kMaxSeqSlots) * kMtpStages * kWindow * kKVDim * 2, S_MTPR);
    sz(e.w.dfly ? kMaxSeqSlots * kHidden * 2 : 0, S_DH);
    sz(e.w.dfly ? kMaxSeqSlots * 3 * kIndexTopK * 4 : 0, S_DP);
    sz(e.w.dfly ? kSpecCompMaxRows * 3 * kIndexTopK * 4 : 0, S_DS);
    sz(size_t(kMaxSeqSlots) * kPageTableStride * 4, S_PT);
    sz(size_t(kMaxSeqSlots) * 3 * 4 * kKVDim * 4, S_CST);
    sz(e.w.dfly ? kMaxSeqSlots*kDflyWindowBytes : 0, S_DWIN);
    sz(e.w.dfly ? 3*rows*kKVDim*2 : 0, S_DSTAGE);
    sz(kSpecSnapBytes, S_SNAP);
    e.dfly_kv_page_cap = e.w.dfly ? std::min<uint64_t>(e.dfly_kv_page_cap,
                                                       e.cfg.kv_pool_bytes / HM_KV_PAGE_BYTES) : 0;
    sz(size_t(e.dfly_kv_page_cap)*kWindow*kKVDim*2, S_DKV);
    sz(kPrefixSlots*prefix_bytes(bool(e.w.dfly)), S_PREFIX);
    if (hipMalloc(&e.ws, off) != hipSuccess) return HM_ENGINE_E_HIP;
    e.ws_bytes = off;
    const size_t stage_elems = size_t(kMaxRows) * kTopK;
    if (hipHostMalloc(reinterpret_cast<void **>(&e.host_gate_ids), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.host_gate_routes), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.host_job_rows), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.host_job_routes), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.arg_host_buf), kSpecMaxRows * 2 * sizeof(uint32_t),
                      hipHostMallocCoherent) != hipSuccess)
        return HM_ENGINE_E_HIP;
    e.plan.rows.reserve(kMaxRows);
    e.plan.slots.reserve(HM_STEP_MAX_SLOTS);
    e.plan_words_buf.reserve(kMaxPlanWords);
    e.emitted_buf.reserve(kSpecMaxRows);
    e.p_raw_buf.resize(kVocab);
    e.p_probs_buf.reserve(kVocab);
    e.residual_buf.resize(kVocab);
    auto at = [&](int s) { return e.ws + offs[s]; };
    e.h_bf16 = reinterpret_cast<uint16_t *>(at(S_H));
    e.h_bf16_b = reinterpret_cast<uint16_t *>(at(S_HB));
    e.x_norm = reinterpret_cast<uint16_t *>(at(S_XN));
    e.attn_out_x = reinterpret_cast<uint16_t *>(at(S_AO));
    e.ffn_out_x = reinterpret_cast<uint16_t *>(at(S_FO));
    e.kv_full = reinterpret_cast<uint16_t *>(at(S_KV));
    e.qr_full = reinterpret_cast<uint16_t *>(at(S_QR));
    e.q_buf = reinterpret_cast<uint16_t *>(at(S_Q));
    e.attn_packed = at(S_AP);
    e.packed_qkv = at(S_PQ);
    e.window_tmp = at(S_WT);
    e.topk_pos = reinterpret_cast<uint32_t *>(at(S_TOPK));
    e.cand_ids = reinterpret_cast<uint32_t *>(at(S_CAND));
    e.main_hidden = reinterpret_cast<uint16_t *>(at(S_MH));
    e.img_embed = reinterpret_cast<uint16_t *>(at(S_IMG));
    e.hc_mix = reinterpret_cast<float *>(at(S_HCM));
    e.hc_attn24 = reinterpret_cast<float *>(at(S_HCA));
    e.hc_ffn24 = reinterpret_cast<float *>(at(S_HCF));
    e.pre_mix = reinterpret_cast<float *>(at(S_PRE));
    // The initial selector is invariant. Reuse pinned route staging before the first forward.
    static_assert(kTopK >= 4);
    for (unsigned i = 0; i < rows*4; ++i) e.host_gate_routes[i] = i%4 == 0 ? 1.f : 0.f;
    if (hipMemcpyAsync(e.pre_mix,e.host_gate_routes,rows*4*sizeof(float),hipMemcpyHostToDevice,stream)
        != hipSuccess) return HM_ENGINE_E_HIP;
    e.gate_ids = reinterpret_cast<uint32_t *>(at(S_GID));
    e.gate_routes = reinterpret_cast<float *>(at(S_GRT));
    e.gate_logits = reinterpret_cast<float *>(at(S_GL));
    e.moe_f32 = reinterpret_cast<float *>(at(S_MOE));
    e.moe_groups = at(S_MGRP);
    e.moe_grouped_scratch = at(S_MGS);
    e.moe_dedup_scratch = at(S_DEDUP);
    e.moe_grouped_scratch_bytes = moe_grouped_bytes;
    e.moe_counts = reinterpret_cast<uint32_t *>(at(S_MCNT));
    e.moe_offsets = reinterpret_cast<uint32_t *>(at(S_MOFF));
    e.moe_jobs = reinterpret_cast<uint32_t *>(at(S_MJOB));
    e.index_q_packed = reinterpret_cast<uint32_t *>(at(S_IQP));
    e.index_weights = reinterpret_cast<float *>(at(S_IW));
    e.index_lengths = reinterpret_cast<uint32_t *>(at(S_IL));
    e.index_logits = reinterpret_cast<float *>(at(S_ILOG));
    // On the same stream, selection follows projection and finishes before KV unpack.
    e.index_scratch = reinterpret_cast<uint32_t *>(at(S_TB));
    e.index_q_bf16 = reinterpret_cast<uint16_t *>(at(S_IQB));
    e.coll_f32 = reinterpret_cast<float *>(at(S_COLL));
    e.tmp_f32 = reinterpret_cast<float *>(at(S_TF));
    e.tmp_f32_bytes = kTmpF32Bytes;
    e.tmp_bf16 = reinterpret_cast<uint16_t *>(at(S_TB));
    e.tmp_bf16_bytes = kTmpBf16Bytes;
    e.tmp_u32 = reinterpret_cast<uint32_t *>(at(S_TU));
    e.tmp_u32_bytes = 256 * 1024;
    e.decode = reinterpret_cast<DecodeState *>(at(S_DECODE));
    e.row_pos_dev = reinterpret_cast<uint32_t *>(at(S_RPOS));
    e.row_token_dev = reinterpret_cast<uint32_t *>(at(S_RTOK));
    e.row_embed_row_dev = reinterpret_cast<uint32_t *>(at(S_RER));
    e.row_kind_dev = at(S_RK);
    e.row_mask_dev = at(S_RM);
    e.attn_kv = reinterpret_cast<uint16_t *>(at(S_AKV));
    e.attn_idx = reinterpret_cast<int32_t *>(at(S_AIDX));
    e.attn_idx_batch = reinterpret_cast<int32_t *>(at(S_AIB));
    e.seq_page_table_tmp = reinterpret_cast<uint32_t *>(at(S_SPT));
    e.comp_in = reinterpret_cast<uint16_t *>(at(S_CIN));
    e.comp_latent = reinterpret_cast<uint16_t *>(at(S_CLAT));
    e.comp_key = reinterpret_cast<uint16_t *>(at(S_CKEY));
    e.comp_kv_f32 = reinterpret_cast<float *>(at(S_CKF));
    e.comp_gate_f32 = reinterpret_cast<float *>(at(S_CGF));
    e.comp_kv_pairs = reinterpret_cast<float *>(at(S_CKP));
    e.comp_gate_pairs = reinterpret_cast<float *>(at(S_CGP));
    e.group_start_dev = reinterpret_cast<uint32_t *>(at(S_GSTART));
    e.group_last_dev = reinterpret_cast<uint32_t *>(at(S_GLAST));
    static_assert(kTmpF32Bytes >= kMaxRows*25*8*sizeof(float));
    e.hc_partial = e.tmp_f32;
    e.hc_counters = reinterpret_cast<uint32_t *>(at(S_HCCT));
    e.eng_payload_dev = at(S_EPAY);
    e.eng_embed = reinterpret_cast<uint16_t *>(at(S_EEMB));
    e.eng_kv_bf16 = reinterpret_cast<uint16_t *>(at(S_EKV));
    e.gate_bias_buf = reinterpret_cast<float *>(at(S_GB));
    e.gate_bias_vl_buf = reinterpret_cast<float *>(at(S_GBV));
    e.window_ring = at(S_WRING);
    e.mtp_ring = reinterpret_cast<uint8_t *>(at(S_MTPR));
    e.page_table_dev = reinterpret_cast<uint32_t *>(at(S_PT));
    e.comp_state = reinterpret_cast<float *>(at(S_CST));
    e.spec_snap = at(S_SNAP);
    e.prefix_storage = at(S_PREFIX);
    e.dfly_global_kv = e.dfly_kv_page_cap ? reinterpret_cast<uint16_t *>(at(S_DKV)) : nullptr;
    e.dfly_hidden = reinterpret_cast<uint16_t *>(at(S_DH));
    e.dfly_picks = reinterpret_cast<int32_t *>(at(S_DP));
    e.dfly_topk_save = reinterpret_cast<int32_t *>(at(S_DS));
    e.dfly_window = reinterpret_cast<uint16_t *>(at(S_DWIN));
    e.dfly_staged = reinterpret_cast<uint16_t *>(at(S_DSTAGE));
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    /* KV page pool */
    uint64_t slots64 = e.cfg.kv_pool_bytes / HM_KV_PAGE_BYTES;
    if (slots64 < 1) return HM_ENGINE_E_INVALID;
    slots64 = std::min<uint64_t>(slots64, HM_KV_PAGE_SLOTS);
    e.kv_page_slot_count = uint32_t(slots64);
    // M=1, ratio 2: a step with no completed pair packs zero into an unreachable
    // scratch page. Only the real pool participates in allocation or attention.
    size_t pool_bytes = size_t(slots64 + unsigned(e.hip_graphs)) * HM_KV_PAGE_BYTES;
    if (hipMalloc(reinterpret_cast<void **>(&e.kv_pages), pool_bytes) != hipSuccess)
        return HM_ENGINE_E_HIP;
    init_pages(e);
    if (hipMemsetAsync(e.hc_counters, 0, 256, stream) != hipSuccess) return HM_ENGINE_E_HIP;
    /* Env validation */
    ops::set_ctx(e.stream, e.device_error);
    return HM_ENGINE_OK;
}

SeqState *seq_lookup(Engine &e, uint32_t seq_id, bool create) {
    auto it = e.seqs.find(seq_id);
    if (it != e.seqs.end()) return it->second;
    if (!create) return nullptr;
    int slot = -1;
    for (int i = 0; i < kMaxSeqSlots; ++i)
        if (!e.slot_seq[i]) { slot = i; break; }
    if (slot < 0) return nullptr;
    SeqState *s = new SeqState();
    s->seq_id = seq_id;
    s->slot = slot;
    if (e.w.dfly) {
        s->dfly_prev_x_norm = e.dfly_hidden + slot * kHidden;
        s->dfly_prev_topk = e.dfly_picks + slot * 3 * kIndexTopK;
    }
    s->active = true;
    s->pages.assign(kPageTableStride, UINT32_MAX);
    s->eng_hist[0] = s->eng_hist[1] = s->eng_hist[2] = -1;
    /* memset the device page table (all pages absent) */
    hipMemset(static_cast<void *>(e.page_table_dev + size_t(slot) * kPageTableStride), 0xFF,
              size_t(kPageTableStride) * 4);
    /* Compressor state: kv 0, gate -inf. */
    std::vector<float> init(3 * 4 * kKVDim, 0.f);
    for (int cidx = 0; cidx < 3; ++cidx) {
        for (int j = 0; j < 2 * kKVDim; ++j)
            init[(cidx * 4 + 2) * kKVDim + j] = -INFINITY;
    }
    hipMemcpy(e.comp_state + size_t(slot) * 3 * 4 * kKVDim, init.data(),
              size_t(3 * 4 * kKVDim) * 4, hipMemcpyHostToDevice);
    auto pi = e.pending_images.find(seq_id);
    if (pi != e.pending_images.end()) {
        s->images = std::move(pi->second);
        e.pending_images.erase(pi);
    }
    auto ps = e.pending_sp.find(seq_id);
    if (ps != e.pending_sp.end()) {
        s->sp = ps->second;
        s->has_sample = true;
        e.pending_sp.erase(ps);
    }
    s->rng = Rng(s->sp.seed);
    e.slot_seq[slot] = s;
    e.seqs.emplace(seq_id, s);
    return s;
}

void seq_reset(Engine &e, SeqState &s) {
    for (uint32_t pg : s.pages)
        if (pg != UINT32_MAX) release_page(e, pg);
    if (s.slot >= 0 && s.slot < int(e.slot_seq.size()) && e.slot_seq[s.slot] == &s)
        e.slot_seq[s.slot] = nullptr;
    auto it = e.seqs.find(s.seq_id);
    if (it != e.seqs.end() && it->second == &s) e.seqs.erase(it);
    delete &s;
}

/* ---------------------------- fabric connect ---------------------------- */
static hm_engine_status_t fill_gate_biases(Engine &e) {
    size_t base = 0;
    for (int l = 0; l < int(e.w.layers.size()); ++l) {
        bool text = l < kLayers;
        uint32_t experts = text ? kExperts : kMtpExperts;
        ModelWeights::LayerW &L = e.w.layers[l];
        if (L.gate_bias.replicated) {
            if (hipMemcpy(e.gate_bias_buf + base, L.gate_bias.ptr,
                          size_t(experts) * 4, hipMemcpyDeviceToDevice) != hipSuccess)
                return HM_ENGINE_E_HIP;
            if (hipMemcpy(e.gate_bias_vl_buf + base, L.gate_bias_vl.ptr,
                          size_t(experts) * 4, hipMemcpyDeviceToDevice) != hipSuccess)
                return HM_ENGINE_E_HIP;
        } else {
            hm_engine_status_t st = allgather_rows_f32(
                e, reinterpret_cast<const float *>(L.gate_bias.ptr), L.gate_rows, 1, L.gate_off,
                experts, e.gate_bias_buf + base);
            if (st != HM_ENGINE_OK) return st;
            st = allgather_rows_f32(e, reinterpret_cast<const float *>(L.gate_bias_vl.ptr),
                                    L.gate_rows, 1, L.gate_off, experts, e.gate_bias_vl_buf + base);
            if (st != HM_ENGINE_OK) return st;
        }
        L.gate_bias_all = e.gate_bias_buf + base;
        L.gate_bias_vl_all = e.gate_bias_vl_buf + base;
        base += experts;
    }
    return HM_ENGINE_OK;
}

static hm_engine_status_t load_token_map(Engine &e, const char *path) {
    if (!path) return HM_ENGINE_E_INVALID;
    std::ifstream in(path, std::ios::binary);
    if (!in) return HM_ENGINE_E_LOAD;
    std::vector<uint32_t> map(kVocab);
    in.read(reinterpret_cast<char *>(map.data()), std::streamsize(map.size() * 4));
    if (!in || in.gcount() != std::streamsize(map.size() * 4)) return HM_ENGINE_E_LOAD;
    std::vector<uint8_t> seen(HM_ENGRAM_COMPRESSED_VOCAB, 0);
    uint32_t distinct = 0;
    for (uint32_t v : map) {
        if (v >= HM_ENGRAM_COMPRESSED_VOCAB) return HM_ENGINE_E_LOAD;
        if (!seen[v]) { seen[v] = 1; ++distinct; }
    }
    if (distinct != HM_ENGRAM_COMPRESSED_VOCAB) return HM_ENGINE_E_LOAD;
    e.engram_token_map = new uint32_t[kVocab];
    std::memcpy(e.engram_token_map, map.data(), size_t(kVocab) * 4);
    return HM_ENGINE_OK;
}

static hm_engine_status_t setup_engram(Engine &e, const hm_runtime_fabric_config_t &cfg) {
    if (!cfg.engram_token_map_path || !cfg.engram_layer1_path || !cfg.engram_layer14_path)
        return HM_ENGINE_E_INVALID;
    if (!e.w.engram_cols_loaded[0] || !e.w.engram_cols_loaded[1]) return HM_ENGINE_E_LOAD;
    e.engram_hot_bytes = cfg.engram_hot_bytes;
    hm_engine_status_t st = load_token_map(e, cfg.engram_token_map_path);
    if (st != HM_ENGINE_OK) return st;
    const char *paths[2] = {cfg.engram_layer1_path, cfg.engram_layer14_path};
    /* Split one unified engram_hot_bytes budget cleanly: 75% Tier-0 (4-gram L1/L14), 25% Tier-1. */
    uint64_t total_hot_bytes = std::max(cfg.engram_hot_bytes, e.cfg.hot_cache_bytes);
    uint64_t tier0_bytes = (total_hot_bytes * 3) / 4;
    uint64_t tier1_bytes = total_hot_bytes - tier0_bytes;
    uint64_t remaining = tier0_bytes / HM_ENGRAM_ROW_SLOT_BYTES;
    for (int li = 0; li < 2; ++li) {
        struct stat sb{};
        uint64_t expected_blocks =
            (e.w.engram_total_rows[li] + HM_ENGRAM_ROWS_PER_BLOCK - 1) / HM_ENGRAM_ROWS_PER_BLOCK;
        uint64_t expected_bytes = expected_blocks * HM_ENGRAM_BLOCK_BYTES;
        if (stat(paths[li], &sb) != 0 || uint64_t(sb.st_size) != expected_bytes) {
            std::fprintf(stderr,
                         "halomesh_runtime: engram[%d] size mismatch: got=%llu expected=%llu\n",
                         li, static_cast<unsigned long long>(sb.st_size),
                         static_cast<unsigned long long>(expected_bytes));
            return HM_ENGINE_E_LOAD;
        }
        hm_transport_status_t tst = hm_engram_reader_open(paths[li], 16, &e.eng_reader[li]);
        if (tst != HM_TRANSPORT_OK) {
            std::fprintf(stderr, "halomesh_runtime: engram[%d] reader_open failed: %d\n", li,
                         int(tst));
            return HM_ENGINE_E_LOAD;
        }
        /* Derive contiguous 4-gram (col >= 16) local row range directly from manifest columns. */
        uint64_t family_start = 0, family_rows = 0;
        bool found_4g = false;
        for (int j = 0; j < 8; ++j) {
            uint32_t col = e.w.engram_cols[li][j];
            if (col >= 16) {
                if (!found_4g) {
                    family_start = e.w.engram_col_starts[li][j];
                    found_4g = true;
                }
                family_rows += hm_engram_bucket_prime(uint32_t(li), col);
            }
        }
        uint64_t want = 0;
        if (remaining > 0 && found_4g && family_rows > 0) {
            uint64_t share = li == 0 ? (remaining * 2) / 3 : remaining;
            want = std::min(family_rows, share);
            remaining -= want;
        }
        if (want > 0) {
            hm_engram_tier0_config_t tc{};
            tc.layer_idx = uint32_t(li);
            tc.rank = e.cfg.rank;
            tc.ngram_idx = 2;
            tc.local_row_start = family_start;
            tc.row_count = want;
            tst = hm_engram_tier0_create(&tc, &e.eng_tier0[li]);
            if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_CAPACITY;
            tst = hm_engram_tier0_load(e.eng_tier0[li], paths[li], 60000000000ULL);
            if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_LOAD;
        }
        uint64_t cache_budget = tier1_bytes / 2 / 512;
        if (cache_budget >= 4) {
            hm_engram_cache_config_t cc{};
            cc.capacity_rows = uint32_t(std::min<uint64_t>(cache_budget, 5000000u));
            cc.layer_id = uint32_t(li);
            tst = hm_engram_cache_create(&cc, &e.eng_tier1[li]);
            if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_CAPACITY;
        }
    }
    return HM_ENGINE_OK;
}

bool runtime_options(Engine &e) {
    auto number = [](const char *name, uint32_t &x, uint32_t lo, uint32_t hi) {
        const char *v = std::getenv(name);
        if (!v) return true;
        const char *end = v + std::strlen(v);
        auto r = std::from_chars(v, end, x);
        return r.ec == std::errc{} && r.ptr == end && x >= lo && x <= hi;
    };
    uint32_t zero = 1, ping = 1, full = 0, graphs = 1, adaptive = 1, spin = 1;
    if (!number("HALOMESH_RDMA_ZEROCOPY", zero, 0, 1) ||
        !number("HALOMESH_GPU_SPIN_SYNC", spin, 0, 1) ||
        !number("HALOMESH_HIP_GRAPHS", graphs, 0, 1) ||
        !number("HALOMESH_BATCH_SPEC_ADAPTIVE", adaptive, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG", ping, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG_MIN", e.pingpong_min, 1, kMaxRows) ||
        !number("HALOMESH_MOE_GROUPED_MIN_M", e.grouped_min, 17, kMoeGroupedMaxRows) ||
        !number("HALOMESH_DSPARK_K", e.dspark_k, 1, kMtpBlock) ||
        !number("HALOMESH_SUFFIX_MAX_K", e.suffix_limit, 0, kSpecMaxDrafts) ||
        !number("HALOMESH_SUFFIX_MIN_MATCH", e.suffix_min, 4, 12) ||
        !number("HALOMESH_DFLY_KV_PAGES", e.dfly_kv_page_cap, 0, HM_KV_PAGE_SLOTS) ||
        !number("HALOMESH_DFLY_SHORTLIST_K", e.shortlist, 0, kVocab) ||
        !number("HALOMESH_DFLY_FULL_HEAD", full, 0, 1)) return false;
    e.hip_graphs = graphs;
    e.adaptive = adaptive;
    e.gpu_spin_sync = spin;
    e.rdma_zero_copy = zero;
    e.pingpong = ping;
    if (full) e.shortlist = 0;
    return true;
}

static void *coherent_alloc(size_t bytes, void *) {
    return coherent_pool(bytes, [](size_t n) -> void * {
        void *p = nullptr;
        auto status = hipHostMalloc(&p, n, hipHostMallocCoherent | hipHostMallocMapped);
        return status == hipSuccess ? p : nullptr;
    }, [](void *p) -> void * {
        void *dev = nullptr;
        return hipHostGetDevicePointer(&dev, p, 0) == hipSuccess ? dev : nullptr;
    }, [](void *p) { hipHostFree(p); });
}
static void coherent_free(void *ptr, size_t, void *) { hipHostFree(ptr); }

hm_engine_status_t init_gpu_sync(Engine &e) {
    if (!e.rdma_zero_copy || !e.gpu_spin_sync || e.gpu_sync_flag) return HM_ENGINE_OK;
    e.gpu_sync_flag = static_cast<uint64_t *>(coherent_alloc(4096,nullptr));
    if (!e.gpu_sync_flag) return HM_ENGINE_E_HIP;
    __atomic_store_n(e.gpu_sync_flag,e.gpu_sync_seq,__ATOMIC_RELEASE);
    return HM_ENGINE_OK;
}

hm_engine_status_t engine_connect_fabric(Engine &e, const hm_runtime_fabric_config_t &cfg) {
    if (cfg.abi_version != HM_RUNTIME_ABI_VERSION || cfg.node_id >= 3 ||
        cfg.node_id != e.cfg.rank ||
        (cfg.qps_per_peer != 1 && cfg.qps_per_peer != 2 && cfg.qps_per_peer != 4) ||
        !cfg.key_path || !cfg.links[0].dev_name || !cfg.links[0].local_ip ||
        !cfg.links[0].peer_ip || !cfg.links[1].dev_name || !cfg.links[1].local_ip ||
        !cfg.links[1].peer_ip)
        return HM_ENGINE_E_INVALID;
    if (!e.load_done) return HM_ENGINE_E_LOAD;
    if (e.fabric_ready) return HM_ENGINE_E_INVALID;
    if (!runtime_options(e)) return HM_ENGINE_E_INVALID;
    if (init_gpu_sync(e) != HM_ENGINE_OK) return HM_ENGINE_E_HIP;
    hm_rdma_config_t rc{};
    if (hm_rdma_config_default(&rc, cfg.node_id) != HM_TRANSPORT_OK) return HM_ENGINE_E_RDMA;
    if (!rc.slots || rc.slots > HM_RDMA_MAX_SLOTS) return HM_ENGINE_E_RDMA;
    if (e.hip_graphs) e.graphs.resize(std::size(kDecodeRows)*2*kLayers*rc.slots);
    rc.max_payload_bytes = uint32_t(kRdmaMaxPayload);
    rc.qps_per_peer = cfg.qps_per_peer;
    rc.collective_timeout_ns = 1000000000ULL; /* max allowed by hm_rdma_engine_create (1 s) */
    std::snprintf(rc.key_path, sizeof(rc.key_path), "%s", cfg.key_path);
    for (int i = 0; i < 2; ++i) {
        const hm_runtime_link_cfg_t &l = cfg.links[i];
        std::snprintf(rc.links[i].dev_name, sizeof(rc.links[i].dev_name), "%s", l.dev_name);
        if (l.netdev) std::snprintf(rc.links[i].netdev, sizeof(rc.links[i].netdev), "%s", l.netdev);
        std::snprintf(rc.links[i].local_ip, sizeof(rc.links[i].local_ip), "%s", l.local_ip);
        std::snprintf(rc.links[i].peer_ip, sizeof(rc.links[i].peer_ip), "%s", l.peer_ip);
        rc.links[i].peer_id = l.peer_id;
        rc.links[i].gid_index = l.gid_index;
        rc.links[i].port_num = l.port_num ? l.port_num : 1;
    }
    hm_rdma_engine_t *rdma = nullptr;
    hm_transport_status_t tst = hm_rdma_engine_create_with_alloc(
        &rc, e.rdma_zero_copy ? coherent_alloc : nullptr, e.rdma_zero_copy ? coherent_free : nullptr,
        nullptr, &rdma);
    if (tst != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "halomesh_runtime: hm_rdma_engine_create failed: %d\n", int(tst));
        return HM_ENGINE_E_RDMA;
    }
    hm_rdma_local_info_t local{};
    hm_rdma_local_info_t peers[2];
    uint32_t timeout_ms = cfg.timeout_ms ? std::clamp<uint32_t>(cfg.timeout_ms, 1000, 60000) : 30000;
    tst = hm_rdma_engine_local_info(rdma, &local);
    if (tst == HM_TRANSPORT_OK) tst = hm_rdma_engine_bootstrap(&rc, &local, peers, timeout_ms);
    if (tst == HM_TRANSPORT_OK) tst = hm_rdma_engine_connect(rdma, peers, 2);
    if (tst != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "halomesh_runtime: fabric bootstrap/connect failed: %d\n", int(tst));
        hm_rdma_engine_destroy(rdma);
        return HM_ENGINE_E_RDMA;
    }
    e.fabric.rdma = rdma;
    e.fabric.connected = true;
    e.fabric.node_id = cfg.node_id;
    for (int i = 0; i < 3; ++i) e.fabric.peer_link[i] = -1;
    e.fabric.peer_link[rc.links[0].peer_id] = 0;
    e.fabric.peer_link[rc.links[1].peer_id] = 1;
    hm_engine_status_t st = workspace_init(e);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: workspace_init failed: %d\n", int(st));
        return st;
    }
    ops::set_ctx(e.stream, e.device_error);
    st = fill_gate_biases(e);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: fill_gate_biases failed: %d rdma_health=%d\n",
                     int(st), int(hm_rdma_engine_health(e.fabric.rdma)));
        return st;
    }
    if (e.w.tensors.count("vision.patch_embed.proj.weight")) {
        st = vision_gather_weights(e);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr,
                         "halomesh_runtime: vision_gather_weights failed: %d rdma_health=%d\n",
                         int(st), int(hm_rdma_engine_health(e.fabric.rdma)));
            return st;
        }
    }
    st = setup_engram(e, cfg);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: setup_engram failed: %d\n", int(st));
        return st;
    }
    /* Startup readiness barrier: verify all 3 ranks completed setup with matching QPs and geometry. */
    {
        hm_rdma_inline_exchange_t ex{};
        uint32_t signature = uint32_t(bool(e.w.dfly));
        for (uint32_t opt : {kInlinePicks, e.suffix_limit, e.suffix_min, e.dspark_k, e.shortlist,
                             e.kv_page_slot_count, e.dfly_kv_page_cap, e.grouped_min, e.pingpong_min,
                             kSpecSlots, kSpecBatchRows, uint32_t(e.hip_graphs), uint32_t(e.adaptive),
                             uint32_t(e.pingpong), uint32_t(e.rdma_zero_copy), uint32_t(e.gpu_spin_sync)})
            signature = (signature ^ opt) * 16777619u;
        uint32_t hdr[3] = {kCmdReady, cfg.qps_per_peer, signature};
        ex.length = sizeof(hdr);
        std::memcpy(ex.local, hdr, sizeof(hdr));
        st = exchange_inline(e, ex, 30000000000ULL);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr,
                         "halomesh_runtime: readiness barrier failed: %d rdma_health=%d\n",
                         int(st), int(hm_rdma_engine_health(e.fabric.rdma)));
            return st;
        }
        for (int p = 0; p < 2; ++p) {
            uint32_t ph[3] = {};
            std::memcpy(ph, ex.peer[p], sizeof(ph));
            if (ph[0] != kCmdReady || ph[1] != cfg.qps_per_peer || ph[2] != signature) return HM_ENGINE_E_PROTOCOL;
        }
    }
    e.prefetch.start(e);
    if (e.pingpong) start_prefill_worker(e);
    e.fabric_ready = true;
    e.fabric_fatal = false;
    if (e.cfg.rank == 0) {
        e.hb_stop.store(false, std::memory_order_release);
        e.hb_started = true;
        e.hb_thread = std::thread([&e]() {
            while (!e.hb_stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                if (e.hb_stop.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(e.fabric_mu, std::try_to_lock);
                if (!lk.owns_lock() || e.hb_stop.load(std::memory_order_acquire) || e.fabric_fatal)
                    continue;
                hm_engine_status_t hst = exchange_cmd(e, kCmdHeartbeat, 0, 0, nullptr, nullptr, nullptr);
                if (hst != HM_ENGINE_OK) {
                    e.fabric_fatal = true;
                    break;
                }
            }
        });
    }
    return HM_ENGINE_OK;
}

void engine_release_fabric(Engine &e) {
    if (e.hb_started) {
        e.hb_stop.store(true, std::memory_order_release);
        if (e.hb_thread.joinable()) e.hb_thread.join();
        e.hb_started = false;
    }
    if (e.cfg.rank == 0 && e.fabric_ready && !e.fabric_fatal && e.fabric.connected) {
        std::lock_guard<std::mutex> lk(e.fabric_mu);
        (void)exchange_cmd(e, kCmdShutdown, 0, 0, nullptr, nullptr, nullptr);
    }
    workspace_free(e);
    if (e.fabric.rdma) { hm_rdma_engine_destroy(e.fabric.rdma); e.fabric.rdma = nullptr; }
    e.fabric.connected = false;
    e.fabric_ready = false;
}

/* ---------------------------- plan serialization ------------------------ */
static void push32(std::vector<uint32_t> &v, uint32_t x) { v.push_back(x); }
static uint32_t rd32(const std::vector<uint32_t> &v, size_t &i) { return i < v.size() ? v[i++] : 0; }

hm_engine_status_t plan_build_words(const StepPlan &plan, std::vector<uint32_t> &words) {
    words.clear();
    push32(words, kPlanMagic);
    push32(words, 0); /* total words, patched below */
    push32(words, uint32_t(plan.step_id));
    push32(words, uint32_t(plan.step_id >> 32));
    push32(words, uint32_t(plan.kv_generation));
    push32(words, uint32_t(plan.kv_generation >> 32));
    push32(words, plan.flags);
    push32(words, plan.tree_lo);
    push32(words, plan.tree_hi);
    push32(words, uint32_t(plan.slots.size()));
    push32(words, uint32_t(plan.rows.size()));
    push32(words, plan.n_image_rows);
    push32(words, plan.spec_verify);
    push32(words, plan.spec_replay);
    push32(words, uint32_t(plan.prefix_pins));
    push32(words, uint32_t(plan.prefix_pins >> 32));
    for (uint32_t token : plan.spec_drafts) push32(words, token);
    for (const auto &sm : plan.slots) {
        push32(words, sm.seq_id);
        push32(words, sm.pos);
        push32(words, sm.token_count);
        push32(words, uint32_t(sm.kind) | (uint32_t(sm.flags) << 8));
        float t = sm.sp.temperature, tp = sm.sp.top_p;
        uint32_t tb, tpb;
        std::memcpy(&tb, &t, 4);
        std::memcpy(&tpb, &tp, 4);
        push32(words, tb);
        push32(words, tpb);
        push32(words, sm.sp.top_k);
        push32(words, uint32_t(sm.sp.seed));
        push32(words, uint32_t(sm.sp.seed >> 32));
        push32(words, sm.sp.max_tokens);
        push32(words, sm.sp.eos_token_id);
        push32(words, sm.sp.flags);
        push32(words, uint32_t(sm.prefix.scope));
        push32(words, uint32_t(sm.prefix.scope >> 32));
        push32(words, sm.prefix.target);
        push32(words, sm.prefix.id);
    }
    for (const auto &r : plan.rows) {
        push32(words, r.seq_id);
        push32(words, r.abs_pos);
        push32(words, r.token_id);
        push32(words, r.kind);
        push32(words, r.slot_index);
        push32(words, r.image_embed_row);
        push32(words, r.flags);
    }
    words[1] = uint32_t(words.size());
    return HM_ENGINE_OK;
}

bool valid_spec_batch(const StepPlan &plan) {
    const size_t n = plan.slots.size();
    if (n < 2 || n > HM_STEP_MAX_SLOTS || plan.rows.size() > kSpecBatchRows || plan.n_image_rows)
        return false;
    uint32_t base = 0, decodes = 0, prefills = 0;
    for (unsigned i = 0; i < n; ++i) {
        const auto &slot = plan.slots[i];
        for (unsigned j = 0; j < i; ++j)
            if (plan.slots[j].seq_id == slot.seq_id) return false;
        if (slot.kind == 3 && !slot.token_count) continue;
        if (!slot.token_count || slot.token_count > plan.rows.size()-base ||
            uint64_t(slot.pos)+slot.token_count > HM_CONTEXT_MAX) return false;
        if (slot.kind == 1) {
            if (++prefills > 1 || !(plan.flags & kPrefillRing)) return false;
        } else if (slot.kind || !(slot.sp.flags & 1u) || ++decodes > kSpecSlots) return false;
        for (unsigned j = 0; j < slot.token_count; ++j) {
            const auto &row = plan.rows[base+j];
            bool emit = !slot.kind || ((slot.flags & 1u) && j+1 == slot.token_count);
            if (row.seq_id != slot.seq_id || row.slot_index != i || row.kind ||
                row.flags != (emit ? 3u : 1u) || row.abs_pos != slot.pos+j ||
                row.token_id >= kVocab || (!slot.kind && j && row.token_id != plan.spec_drafts[base+j-1]))
                return false;
        }
        base += slot.token_count;
    }
    return decodes && base == plan.rows.size();
}

void plan_parse_words(const std::vector<uint32_t> &words, StepPlan &plan) {
    plan.clear();
    size_t i = 0;
    uint32_t magic = rd32(words, i);
    if (magic != kPlanMagic) return;
    uint32_t total = rd32(words, i);
    if (total != words.size()) return;
    uint32_t slo = rd32(words, i), shi = rd32(words, i);
    plan.step_id = uint64_t(slo) | (uint64_t(shi) << 32);
    uint32_t glo = rd32(words, i), ghi = rd32(words, i);
    plan.kv_generation = uint64_t(glo) | (uint64_t(ghi) << 32);
    plan.flags = rd32(words, i);
    plan.tree_lo = rd32(words, i);
    plan.tree_hi = rd32(words, i);
    uint32_t nslots = rd32(words, i), nrows = rd32(words, i);
    plan.n_image_rows = rd32(words, i);
    plan.spec_verify = rd32(words, i);
    plan.spec_replay = rd32(words, i);
    plan.prefix_pins = rd32(words, i);
    plan.prefix_pins |= uint64_t(rd32(words, i)) << 32;
    for (auto &token : plan.spec_drafts) token = rd32(words, i);
    if (nslots > HM_STEP_MAX_SLOTS || nrows > kMaxRows ||
        total != kPlanHeaderWords + nslots*kPlanSlotWords + nrows*7 ||
        (plan.spec_verify && (!nrows || nrows > kSpecMaxRows || !nslots))) {
        plan.clear();
        return;
    }
    plan.slots.resize(nslots);
    for (uint32_t s = 0; s < nslots; ++s) {
        auto &sm = plan.slots[s];
        sm.seq_id = rd32(words, i);
        sm.pos = rd32(words, i);
        sm.token_count = rd32(words, i);
        uint32_t kf = rd32(words, i);
        sm.kind = uint8_t(kf & 0xff);
        sm.flags = uint8_t(kf >> 8);
        uint32_t tb = rd32(words, i), tpb = rd32(words, i);
        std::memcpy(&sm.sp.temperature, &tb, 4);
        std::memcpy(&sm.sp.top_p, &tpb, 4);
        sm.sp.top_k = rd32(words, i);
        uint32_t sl = rd32(words, i), sh = rd32(words, i);
        sm.sp.seed = uint64_t(sl) | (uint64_t(sh) << 32);
        sm.sp.max_tokens = rd32(words, i);
        sm.sp.eos_token_id = rd32(words, i);
        sm.sp.flags = rd32(words, i);
        sm.prefix.scope = rd32(words, i);
        sm.prefix.scope |= uint64_t(rd32(words, i)) << 32;
        sm.prefix.target = rd32(words, i);
        sm.prefix.id = rd32(words, i);
        if (sm.prefix.id > kNoPrefix || sm.prefix.target > HM_CONTEXT_MAX ||
            sm.prefix.target % kWindow || ((sm.prefix.target || sm.prefix.id != kNoPrefix) &&
            (sm.kind != 1 || !(sm.flags & 2u)))) {
            plan.clear();
            return;
        }
    }
    plan.rows.resize(nrows);
    for (uint32_t r = 0; r < nrows; ++r) {
        auto &rp = plan.rows[r];
        rp.seq_id = rd32(words, i);
        rp.abs_pos = rd32(words, i);
        rp.token_id = rd32(words, i);
        rp.kind = rd32(words, i);
        rp.slot_index = rd32(words, i);
        rp.image_embed_row = rd32(words, i);
        rp.flags = rd32(words, i);
    }
    if (plan.spec_verify && nslots > 1 && !valid_spec_batch(plan)) plan.clear();
}

// Share the verification budget evenly, returning unused rows to longer suffixes.
static hm_engine_status_t batch_draft_counts(Engine &e, const hm_step_batch_t &batch,
                                             uint32_t *counts, bool &verify) {
    if (batch.n_slots < 2) return HM_ENGINE_OK;
    uint32_t available[HM_STEP_MAX_SLOTS]{}, decodes = 0, prefill = 0;
    unsigned active = std::count_if(batch.slots,batch.slots+batch.n_slots,
                                    [](auto &slot) { return !slot.kind; });
    bool any = false;
    for (unsigned i = 0; i < batch.n_slots; ++i) {
        const auto &slot = batch.slots[i];
        if (slot.kind == 3) continue;
        if (slot.kind == 1 && !prefill && (batch.flags & kPrefillRing)) {
            prefill = slot.token_count;
            continue;
        }
        if (slot.kind || slot.token_count != 1 || !(slot.flags & 1u) || ++decodes > kSpecSlots)
            return HM_ENGINE_OK;
        auto *s = seq_lookup(e, slot.seq_id, false);
        if (!s || !(s->sp.flags & 1u)) return HM_ENGINE_OK;
        auto count = std::min(s->pending_draft_count, s->draft_cap(active,e.adaptive));
        available[i] = spec_verify_plan(count, s->pending_drafts,
                                         s->processed, s->emitted, s->sp.max_tokens).rows;
        if (!available[i]) return HM_ENGINE_E_CAPACITY;
        counts[i] = 1;
        any |= available[i] > 1;
    }
    if (!any || prefill+decodes >= kSpecBatchRows) return HM_ENGINE_OK;
    verify = true;
    uint32_t budget = kSpecBatchRows-prefill-decodes;
    while (budget) {
        unsigned before = budget;
        for (unsigned i = 0; i < batch.n_slots && budget; ++i) {
            if (counts[i] < available[i]) {
                ++counts[i];
                --budget;
            }
        }
        if (before == budget) break;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t step_plan_build(Engine &e, const hm_step_batch_t &batch, StepPlan &plan) {
    plan.clear();
    if (batch.abi_version != HM_ENGINE_ABI_VERSION || batch.world_size != HM_ENGINE_WORLD_SIZE ||
        batch.n_slots > HM_STEP_MAX_SLOTS || batch.step_id == 0)
        return HM_ENGINE_E_ABI;
    if (batch.step_id != e.last_step_id + 1) return HM_ENGINE_E_PROTOCOL;
    plan.step_id = batch.step_id;
    plan.kv_generation = batch.kv_generation;
    plan.flags = batch.flags;
    plan.tree_lo = batch.tree_mask_lo;
    plan.tree_hi = batch.tree_mask_hi;
    for (const auto &[seq_id, request] : e.pending_prefix) {
        if (request.id == kNoPrefix) continue;
        bool cancelled = std::any_of(batch.slots, batch.slots+batch.n_slots, [&](auto &slot) {
            return slot.kind == 3 && slot.seq_id == seq_id;
        });
        if (!cancelled) plan.prefix_pins |= uint64_t(1) << request.id;
    }
    std::span<const uint32_t> tokens;
    if (batch.flags & kPrefillRing) {
        if (batch.token_ring_slot >= 4) return HM_ENGINE_E_INVALID;
        auto &ring = e.token_ring[batch.token_ring_slot];
        if (batch.token_ring_offset > ring.size() ||
            batch.token_ring_count > ring.size() - batch.token_ring_offset)
            return HM_ENGINE_E_PROTOCOL;
        tokens = std::span(ring).subspan(batch.token_ring_offset, batch.token_ring_count);
    } else {
        if (batch.n_inline_tokens > HM_STEP_INLINE_TOKENS) return HM_ENGINE_E_PROTOCOL;
        tokens = {batch.inline_tokens, batch.n_inline_tokens};
    }
    for (uint32_t tk : tokens)
        if (tk >= uint32_t(kVocab)) return HM_ENGINE_E_INVALID;
    ops::set_ctx(e.stream, e.device_error);
    clear_device_error(e);
    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    bool batch_verify = false;
    auto spec_status = batch_draft_counts(e, batch, counts, batch_verify);
    if (spec_status != HM_ENGINE_OK) return spec_status;
    // Image placeholders expand to a variable number of rows outside the spec budget.
    if (batch_verify && std::find(tokens.begin(),tokens.end(),kImageToken) != tokens.end())
        batch_verify = false;
    for (uint32_t si = 0; si < batch.n_slots; ++si) {
        const hm_step_slot_t &slot = batch.slots[si];
        for (unsigned j = 0; j < si; ++j)
            if (batch.slots[j].seq_id == slot.seq_id) return HM_ENGINE_E_PROTOCOL;
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.kind = slot.kind;
        meta.flags = slot.flags;
        if (slot.kind == 3) {
            meta.pos = slot.pos;
            e.pending_images.erase(slot.seq_id);
            e.pending_sp.erase(slot.seq_id);
            plan.slots.push_back(meta);
            continue;
        }
        if (slot.kind > 2 || slot.token_count == 0 ||
            slot.token_count > HM_STEP_PREFILL_RING_TOKENS)
            return HM_ENGINE_E_PROTOCOL;
        if (uint32_t(slot.token_offset) > tokens.size() ||
            uint32_t(slot.token_count) > tokens.size() - uint32_t(slot.token_offset))
            return HM_ENGINE_E_PROTOCOL;
        SeqState *s = seq_lookup(e, slot.seq_id, true);
        if (!s) return HM_ENGINE_E_CAPACITY;
        auto pending = e.pending_prefix.find(slot.seq_id);
        if (pending != e.pending_prefix.end()) {
            if (slot.kind != 1 || !(slot.flags & 2u) || s->processed || !s->images.empty())
                return HM_ENGINE_E_PROTOCOL;
            meta.prefix = pending->second;
        }
        meta.sp = s->sp;
        uint32_t start_pos = s->processed;
        if (slot.kind == 1 && (slot.flags & 2u)) {
            if (s->processed) return HM_ENGINE_E_PROTOCOL;
            if (meta.prefix.id != kNoPrefix)
                start_pos = uint32_t(e.prefixes[meta.prefix.id].pages.size())*kWindow;
            if (slot.pos != start_pos) return HM_ENGINE_E_PROTOCOL;
        }
        if ((meta.prefix.target || s->prefix_end) &&
            (slot.kind != 1 || slot.pos != start_pos)) return HM_ENGINE_E_PROTOCOL;
        meta.pos = start_pos;
        uint32_t slot_index = uint32_t(plan.slots.size());
        plan.slots.push_back(meta);
        if ((batch_verify && !slot.kind) || (slot.kind == 0 && batch.n_slots == 1 && slot.token_count == 1 &&
                             (s->sp.flags & 1u) && s->pending_draft_count > 0)) {
            uint32_t count = batch_verify ? counts[si] :
                spec_verify_plan(s->pending_draft_count, s->pending_drafts, start_pos,
                                 s->emitted, s->sp.max_tokens).rows;
            if (!count) return HM_ENGINE_E_CAPACITY;
            plan.spec_verify = 1;
            std::copy_n(s->pending_drafts, count-1, plan.spec_drafts+plan.rows.size());
            uint32_t tok0 = tokens[slot.token_offset];
            for (uint32_t k = 0; k < count; ++k) {
                RowPlan rp{};
                rp.seq_id = slot.seq_id;
                rp.abs_pos = start_pos + k;
                rp.token_id = (k == 0) ? tok0 : s->pending_drafts[k - 1];
                rp.kind = 0;
                rp.slot_index = slot_index;
                rp.image_embed_row = UINT32_MAX;
                rp.flags = 1u | 2u;
                plan.rows.push_back(rp);
            }
            plan.slots[slot_index].token_count = count;
            continue;
        }
        bool emit = (slot.flags & 1u) != 0;
        uint32_t row_start = uint32_t(plan.rows.size());
        for (uint32_t t = 0; t < slot.token_count; ++t) {
            uint32_t tok = tokens[slot.token_offset + t];
            if (tok == kImageToken && (meta.prefix.target || s->prefix_end)) return HM_ENGINE_E_INVALID;
            if (tok == kImageToken && s->next_image >= s->images.size())
                return HM_ENGINE_E_INVALID;
            if (tok == kImageToken) {
                ImageStore &img = s->images[s->next_image];
                ++s->next_image;
                uint16_t *patches = nullptr;
                int llh = 0, llw = 0, vh = 0, vw = 0;
                if (!image_decode_plan(img.bytes.data(), img.bytes.size(), img.media_type.c_str(),
                                       &llh, &llw, &vh, &vw, &patches))
                    return HM_ENGINE_E_INVALID;
                uint32_t n_llm = uint32_t(llh * llw);
                if (plan.n_image_rows + n_llm > uint32_t(kMaxRows)) {
                    std::free(patches);
                    return HM_ENGINE_E_CAPACITY;
                }
                hm_engine_status_t vst = vision_forward(
                    e, llh, llw, vh, vw, patches,
                    e.img_embed + size_t(plan.n_image_rows) * kHidden);
                std::free(patches);
                if (vst != HM_ENGINE_OK) return vst;
                /* Finish rank-0 ViT before waking workers so broadcast_bf16 cannot time out. */
                if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
                    return HM_ENGINE_E_HIP;
                uint32_t embed_base = plan.n_image_rows;
                plan.n_image_rows += n_llm;
                img.encoded = true;
                img.n_llm = int(n_llm);
                img.embed_row_base = embed_base;
                uint32_t pos = start_pos;
                auto add_row = [&](uint32_t kind, uint32_t embed_row) {
                    RowPlan rp{};
                    rp.seq_id = slot.seq_id;
                    rp.abs_pos = pos++;
                    rp.token_id = kImageToken;
                    rp.kind = kind;
                    rp.slot_index = slot_index;
                    rp.image_embed_row = embed_row;
                    rp.flags = 0;
                    plan.rows.push_back(rp);
                };
                add_row(1, UINT32_MAX);
                uint32_t er = 0;
                for (int h = 0; h < llh; ++h) {
                    for (int w = 0; w < llw; ++w)
                        add_row(2, embed_base + er++);
                    add_row(3, UINT32_MAX);
                }
                add_row(4, UINT32_MAX);
                start_pos = pos;
            } else {
                RowPlan rp{};
                rp.seq_id = slot.seq_id;
                rp.abs_pos = start_pos++;
                rp.token_id = tok;
                rp.kind = 0;
                rp.slot_index = slot_index;
                rp.image_embed_row = UINT32_MAX;
                rp.flags = 1u;
                plan.rows.push_back(rp);
            }
            if (plan.rows.size() > uint32_t(kMaxRows)) return HM_ENGINE_E_CAPACITY;
        }
        /* mark emit on the last row of the slot */
        if (emit && plan.rows.size() > row_start) {
            plan.rows.back().flags |= 2u;
        }
        plan.slots[slot_index].token_count = uint32_t(plan.rows.size()) - row_start;
    }
    if (plan.rows.size() > uint32_t(kMaxRows)) return HM_ENGINE_E_CAPACITY;
    return HM_ENGINE_OK;
}

hm_engine_status_t step_plan_broadcast(Engine &e, StepPlan &plan, bool is_rank0) {
    auto &words = e.plan_words_buf;
    uint32_t n = 0;
    if (is_rank0) {
        plan_build_words(plan, words);
        n = uint32_t(words.size());
        hm_engine_status_t st =
            exchange_cmd(e, kCmdStep, n, uint32_t(plan.step_id), nullptr, nullptr, nullptr);
        if (st != HM_ENGINE_OK) return st;
    } else {
        uint32_t cmd = 0, arg1 = 0, arg2 = 0;
        hm_engine_status_t st = exchange_cmd(e, kCmdHeartbeat, 0, 0, &cmd, &arg1, &arg2);
        if (st != HM_ENGINE_OK) return st;
        if (cmd != kCmdStep) return HM_ENGINE_E_PROTOCOL;
        n = arg1;
        if (n < 12 || n > kMaxPlanWords) return HM_ENGINE_E_PROTOCOL;
        words.resize(n);
    }
    hm_engine_status_t st = broadcast_words(e, words.data(), n, is_rank0);
    if (st != HM_ENGINE_OK) return st;
    if (!is_rank0) {
        plan_parse_words(words, plan);
        if (plan.step_id == 0 || plan.slots.size() > HM_STEP_MAX_SLOTS ||
            plan.rows.size() > uint32_t(kMaxRows) || plan.n_image_rows > uint32_t(kMaxRows))
            return HM_ENGINE_E_PROTOCOL;
        for (const auto &r : plan.rows)
            if (r.token_id >= uint32_t(kVocab) || r.kind > 4u ||
                r.slot_index >= plan.slots.size() ||
                (r.kind == 2u && r.image_embed_row >= plan.n_image_rows))
                return HM_ENGINE_E_PROTOCOL;
    }
    if (plan.n_image_rows) {
        uint32_t count = plan.n_image_rows * kHidden;
        if (plan.n_image_rows > uint32_t(kMaxRows)) return HM_ENGINE_E_PROTOCOL;
        st = broadcast_bf16(e, e.img_embed, count);
        if (st != HM_ENGINE_OK) return st;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t run_step(Engine &e, const hm_step_batch_t &batch, hm_token_cb_t cb, void *ctx) {
    if (!e.fabric_ready || e.fabric_fatal) return HM_ENGINE_E_RDMA;
    if (e.cfg.rank != 0) return HM_ENGINE_E_PROTOCOL;
    // Hold step_mu for engine state while leaving fabric_mu unlocked during step_plan_build
    // (which runs rank-0 JPEG decode + ViT) so hb_thread keeps workers alive.
    std::lock_guard<std::mutex> slk(e.step_mu);
    auto &plan = e.plan;
    hm_engine_status_t st = step_plan_build(e, batch, plan);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: step_plan_build failed: %d step=%llu\n", int(st),
                     static_cast<unsigned long long>(batch.step_id));
        return st;
    }
    std::lock_guard<std::mutex> flk(e.fabric_mu);
    if (e.fabric_fatal) return HM_ENGINE_E_RDMA;
    st = step_plan_broadcast(e, plan, true);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: step_plan_broadcast failed: %d step=%llu\n",
                     int(st), static_cast<unsigned long long>(batch.step_id));
        e.fabric_fatal = true;
        return st;
    }
    st = forward_execute(e, plan, cb, ctx);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: forward_execute failed: %d step=%llu\n", int(st),
                     static_cast<unsigned long long>(batch.step_id));
        e.fabric_fatal = true;
        return st;
    }
    e.last_step_id = batch.step_id;
    return HM_ENGINE_OK;
}

hm_engine_status_t run_worker(Engine &e) {
    if (!e.fabric_ready) return HM_ENGINE_E_RDMA;
    for (;;) {
        uint32_t cmd = 0, word_count = 0, step_lo = 0;
        hm_engine_status_t st =
            exchange_cmd(e, kCmdHeartbeat, 0, 0, &cmd, &word_count, &step_lo);
        if (st != HM_ENGINE_OK) return st;
        if (cmd == kCmdHeartbeat) continue;
        if (cmd == kCmdShutdown) return HM_ENGINE_OK;
        if (cmd != kCmdStep || word_count < 12 || word_count > kMaxPlanWords)
            return HM_ENGINE_E_PROTOCOL;
        auto &words = e.plan_words_buf;
        words.resize(word_count);
        st = broadcast_words(e, words.data(), word_count, false);
        if (st != HM_ENGINE_OK) return st;
        auto &plan = e.plan;
        plan_parse_words(words, plan);
        if (plan.step_id == 0 || uint32_t(plan.step_id) != step_lo ||
            plan.slots.size() > HM_STEP_MAX_SLOTS || plan.rows.size() > uint32_t(kMaxRows) ||
            plan.n_image_rows > uint32_t(kMaxRows))
            return HM_ENGINE_E_PROTOCOL;
        for (const auto &r : plan.rows)
            if (r.token_id >= uint32_t(kVocab) || r.kind > 4u ||
                r.slot_index >= plan.slots.size() ||
                (r.kind == 2u && r.image_embed_row >= plan.n_image_rows))
                return HM_ENGINE_E_PROTOCOL;
        if (plan.n_image_rows) {
            st = broadcast_bf16(e, e.img_embed, plan.n_image_rows * kHidden);
            if (st != HM_ENGINE_OK) return st;
        }
        ops::set_ctx(e.stream, e.device_error);
        clear_device_error(e);
        st = forward_execute(e, plan, nullptr, nullptr);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr, "halomesh_runtime: worker forward_execute failed: %d step=%llu\n",
                         int(st), static_cast<unsigned long long>(plan.step_id));
            return st;
        }
        e.last_step_id = plan.step_id;
    }
}

} // namespace hmrt

/* ------------------------------- C ABI ---------------------------------- */
using namespace hmrt;

static hm_engine_status_t validate_engine(hm_engine_t *eng) {
    return eng ? HM_ENGINE_OK : HM_ENGINE_E_INVALID;
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_create(const hm_engine_config_t *cfg,
                                                              hm_engine_t **out) {
    try {
        if (!cfg || !out) return HM_ENGINE_E_INVALID;
        *out = nullptr;
        if (cfg->abi_version != HM_ENGINE_ABI_VERSION || cfg->rank >= 3 || cfg->world_size != 3)
            return HM_ENGINE_E_ABI;
        if (cfg->kv_pool_bytes < HM_KV_PAGE_BYTES) return HM_ENGINE_E_INVALID;
        hm_engine *e = new hm_engine();
        e->cfg = *cfg;
        if (cfg->index_path) e->index_path_str = cfg->index_path;
        if (cfg->tokenizer_path) e->tokenizer_path_str = cfg->tokenizer_path;
        e->cfg.index_path = e->index_path_str.empty() ? nullptr : e->index_path_str.c_str();
        e->cfg.tokenizer_path = e->tokenizer_path_str.empty() ? nullptr : e->tokenizer_path_str.c_str();
        e->last_step_id = 0;
        e->boot_ns = uint64_t(mono_ns());
        e->slot_seq.assign(kMaxSeqSlots, nullptr);
        hm_engine_status_t st = tokenizer_load(*e, e->cfg.tokenizer_path);
        if (st != HM_ENGINE_OK) {
            tokenizer_free(*e);
            delete e;
            return st;
        }
        *out = e;
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API void hm_engine_destroy(hm_engine_t *eng) {
    if (!eng) return;
    try {
        engine_release_fabric(static_cast<Engine &>(*eng));
        tokenizer_free(static_cast<Engine &>(*eng));
        delete static_cast<hm_engine *>(eng);
    } catch (...) {
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_load_shards(hm_engine_t *eng,
                                                                   const hm_load_shards_req_t *req,
                                                                   hm_load_shards_out_t *out) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK || !req) return HM_ENGINE_E_INVALID;
        if (eng->load_done) return HM_ENGINE_E_LOAD;
        return load_shards(*eng, *req, out);
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_tokenize(hm_engine_t *eng,
                                                                const hm_tokenize_req_t *req,
                                                                hm_tokenize_out_t *out) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK || !req || !out) return HM_ENGINE_E_INVALID;
        return tokenizer_encode(*eng, *req, out);
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_step_batch(hm_engine_t *eng,
                                                                  const hm_step_batch_t *batch,
                                                                  hm_token_cb_t cb, void *cb_ctx) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK || !batch) return HM_ENGINE_E_INVALID;
        return run_step(*eng, *batch, cb, cb_ctx);
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_alloc(hm_engine_t *eng, uint64_t bytes,
                                                              void **out_ptr) {
    try {
        if (!eng || !out_ptr || bytes == 0) return HM_ENGINE_E_INVALID;
        *out_ptr = nullptr;
        void *p = nullptr;
        if (hipHostMalloc(&p, size_t(bytes), hipHostMallocMapped) != hipSuccess)
            return HM_ENGINE_E_HIP;
        *out_ptr = p;
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API void hm_engine_free(hm_engine_t *eng, void *ptr) {
    (void)eng;
    if (ptr) hipHostFree(ptr);
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_connect_fabric(
    hm_engine_t *eng, const hm_runtime_fabric_config_t *cfg) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK || !cfg) return HM_ENGINE_E_INVALID;
        return engine_connect_fabric(*eng, *cfg);
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_attach_prefix(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash, const uint32_t *tokens,
    uint32_t token_count, uint32_t *out_matched_tokens) {
    if (!out_matched_tokens) return HM_ENGINE_E_INVALID;
    *out_matched_tokens = 0;
    try {
        if (!eng || eng->cfg.rank || !tokens || !token_count || token_count > HM_CONTEXT_MAX)
            return HM_ENGINE_E_INVALID;
        std::lock_guard<std::mutex> lk(eng->step_mu);
        if (!eng->fabric_ready || eng->fabric_fatal) return HM_ENGINE_E_RDMA;
        if (eng->seqs.contains(seq_id) || eng->pending_prefix.contains(seq_id) ||
            eng->pending_images.contains(seq_id)) return HM_ENGINE_E_INVALID;
        if (eng->pending_prefix.size() >= kMaxSeqSlots) return HM_ENGINE_E_CAPACITY;
        for (uint32_t i = 0; i < token_count; ++i)
            if (tokens[i] >= kVocab || tokens[i] == kImageToken) return HM_ENGINE_E_INVALID;
        uint32_t id = find_prefix(*eng, scope_hash, tokens, token_count);
        if (id > kNoPrefix) return HM_ENGINE_E_PROTOCOL;
        eng->pending_prefix.emplace(seq_id, PrefixRequest{scope_hash, token_count/kWindow*kWindow, id});
        if (id != kNoPrefix) *out_matched_tokens = uint32_t(eng->prefixes[id].pages.size())*kWindow;
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_stage_prefill_tokens(
    hm_engine_t *eng, uint32_t ring_slot, const uint32_t *tokens, uint32_t count) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK || ring_slot >= 4) return HM_ENGINE_E_INVALID;
        if (count > HM_STEP_PREFILL_RING_TOKENS) return HM_ENGINE_E_CAPACITY;
        if (count && !tokens) return HM_ENGINE_E_INVALID;
        std::lock_guard<std::mutex> lk(eng->step_mu);
        if (count) eng->token_ring[ring_slot].assign(tokens, tokens + count);
        else eng->token_ring[ring_slot].clear();
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_images(
    hm_engine_t *eng, uint32_t seq_id, const hm_runtime_image_t *images, uint32_t n_images) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK) return HM_ENGINE_E_INVALID;
        if (n_images && !images) return HM_ENGINE_E_INVALID;
        if (n_images > 32) return HM_ENGINE_E_CAPACITY;
        std::vector<ImageStore> store;
        store.reserve(n_images);
        for (uint32_t i = 0; i < n_images; ++i) {
            if (!images[i].bytes || !images[i].byte_len || images[i].byte_len > (32u << 20))
                return HM_ENGINE_E_INVALID;
            if (images[i].seq_id != seq_id) return HM_ENGINE_E_INVALID;
            ImageStore img;
            img.bytes.assign(images[i].bytes, images[i].bytes + images[i].byte_len);
            img.media_type = images[i].media_type ? images[i].media_type : "";
            img.seq_id = seq_id;
            img.image_index = images[i].image_index;
            store.push_back(std::move(img));
        }
        std::sort(store.begin(), store.end(), [](const ImageStore &a, const ImageStore &b) {
            return a.image_index < b.image_index;
        });
        std::lock_guard<std::mutex> lk(eng->step_mu);
        if (eng->pending_prefix.contains(seq_id)) return HM_ENGINE_E_INVALID;
        auto it = eng->seqs.find(seq_id);
        if (it != eng->seqs.end()) {
            if (it->second->prefix_end || !it->second->images.empty()) return HM_ENGINE_E_INVALID;
            it->second->images = std::move(store);
        } else {
            eng->pending_images[seq_id] = std::move(store);
        }
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_sampling(
    hm_engine_t *eng, const hm_runtime_sample_params_t *params) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK || !params) return HM_ENGINE_E_INVALID;
        SampleParams sp;
        sp.temperature = params->temperature;
        sp.top_p = params->top_p;
        sp.top_k = params->top_k;
        sp.seed = params->seed;
        sp.max_tokens = params->max_tokens;
        sp.eos_token_id = params->eos_token_id;
        sp.flags = params->flags;
        std::lock_guard<std::mutex> lk(eng->step_mu);
        auto it = eng->seqs.find(params->seq_id);
        if (it != eng->seqs.end()) {
            it->second->sp = sp;
            it->second->has_sample = true;
        } else {
            eng->pending_sp[params->seq_id] = sp;
        }
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_run_worker_loop(hm_engine_t *eng) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK) return HM_ENGINE_E_INVALID;
        return run_worker(*eng);
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}
