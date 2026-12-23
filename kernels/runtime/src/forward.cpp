#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

namespace hmrt {

static inline hm_context ctx_of(Engine &e) {
    return hm_context{static_cast<void *>(e.stream), e.device_error};
}
static inline uint16_t *bf_ptr(const TensorRef &t) { return const_cast<uint16_t *>(reinterpret_cast<const uint16_t *>(t.ptr)); }
static inline float *f32_ptr(const TensorRef &t) { return const_cast<float *>(reinterpret_cast<const float *>(t.ptr)); }

hm_engine_status_t linear_bf16_to_bf16(Engine &e, const uint16_t *x, const TensorRef &w,
                                       const TensorRef *scale, uint32_t rows, uint16_t *out) {
    if (!rows) return HM_ENGINE_OK;
    hm_context ctx = ctx_of(e);
    uint32_t n = w.rows, k = w.cols;
    if (n == 0 || k == 0) return HM_ENGINE_E_LOAD;
    if (w.is_zip3) {
        auto status = rows == 1 ? hm_zip3_gemv_bf16(ctx, x, w.zip3, out, n, k)
                                : hm_zip3_gemm_bf16(ctx, x, w.zip3, out, rows, n, k);
        return status == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    if (w.dtype == DType::F8) {
        if (!scale) return HM_ENGINE_E_LOAD;
        hm_weights ww{w.ptr, scale->ptr};
        hm_status_t st = rows == 1
            ? hm_fp8_ue8m0_gemv_bf16(ctx, x, ww, out, HM_BF16, n, k)
            : hm_fp8_ue8m0_gemm_wmma_bf16(ctx, x, ww, out, HM_BF16, rows, n, k);
        return st == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    hm_status_t st = rows == 1
        ? hm_bf16_gemv_bf16(ctx, reinterpret_cast<const hm_bf16 *>(x),
                            reinterpret_cast<const hm_bf16 *>(w.ptr),
                            reinterpret_cast<hm_bf16 *>(out), n, k)
        : hm_bf16_gemm_bf16(ctx, reinterpret_cast<const hm_bf16 *>(x),
                            reinterpret_cast<const hm_bf16 *>(w.ptr),
                            reinterpret_cast<hm_bf16 *>(out), rows, n, k);
    return st == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

hm_engine_status_t linear_bf16_to_f32(Engine &e, const uint16_t *x, const TensorRef &w,
                                      uint32_t rows, float *out) {
    if (!rows) return HM_ENGINE_OK;
    hm_context ctx = ctx_of(e);
    uint32_t n = w.rows, k = w.cols;
    if (w.is_zip3) {
        auto status = rows == 1 ? hm_zip3_gemv(ctx, x, w.zip3, out, n, k)
                                : hm_zip3_gemm(ctx, x, w.zip3, out, rows, n, k);
        return status == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    hm_status_t st = rows == 1
        ? hm_bf16_gemv(ctx, x, reinterpret_cast<const hm_bf16 *>(w.ptr), out, n, k)
        : hm_bf16_gemm(ctx, x, reinterpret_cast<const hm_bf16 *>(w.ptr), out, rows, n, k);
    return st == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}


static hm_engine_status_t gather_topk(Engine &e, const TensorRef &w, const TensorRef *scale,
                                      const uint16_t *x, uint32_t rows, uint16_t *out_full,
                                      uint32_t full_rows) {
    // Row-split or replicated linear output collected on every rank.
    if (w.replicated) return linear_bf16_to_bf16(e, x, w, scale, rows, out_full);
    if (w.cols == 0) return HM_ENGINE_E_LOAD;
    uint16_t *local = e.tmp_bf16;
    hm_engine_status_t st = linear_bf16_to_bf16(e, x, w, scale, rows, local);
    if (st != HM_ENGINE_OK) return st;
    ops::fill_zero(out_full, size_t(rows) * full_rows * 2);
    ops::copy_cols_bf16(local, rows, w.rows, w.row_off, full_rows, out_full);
    return allreduce_bf16_inplace(e, out_full, rows * full_rows, out_full);
}

void moe_bucket_fill(const uint32_t *ids, const float *routes, uint32_t rows, uint32_t topk,
                     uint32_t experts, uint32_t *offsets, uint32_t *cursor,
                     uint32_t *job_rows, float *job_routes) {
    for (uint32_t e = 0; e <= experts; ++e) offsets[e] = 0;
    for (uint32_t i = 0; i < rows * topk; ++i) offsets[size_t(ids[i]) + 1]++;
    for (uint32_t e = 0; e < experts; ++e) offsets[e + 1] += offsets[e];
    for (uint32_t e = 0; e < experts; ++e) cursor[e] = offsets[e];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < topk; ++s) {
            uint32_t id = ids[size_t(r) * topk + s];
            uint32_t pos = cursor[id]++;
            job_rows[pos] = r;
            job_routes[pos] = routes[size_t(r) * topk + s];
        }
    }
}

MoeBucket moe_bucket_experts(const uint32_t *ids, const float *routes, uint32_t rows,
                             uint32_t topk, uint32_t experts) {
    MoeBucket out;
    out.offsets.assign(size_t(experts) + 1, 0);
    out.job_rows.resize(size_t(rows) * topk);
    out.job_routes.resize(size_t(rows) * topk);
    std::vector<uint32_t> cursor;
    cursor.resize(experts);
    moe_bucket_fill(ids, routes, rows, topk, experts, out.offsets.data(), cursor.data(),
                    out.job_rows.data(), out.job_routes.data());
    return out;
}

/* ----------------------------- Engram ---------------------------------- */
struct EngCols {
    int col[8];
    uint64_t start[8];
};
static bool engram_local_cols(Engine &e, int layer_idx, EngCols &out) {
    if (layer_idx < 0 || layer_idx >= 2 || !e.w.engram_cols_loaded[layer_idx]) return false;
    for (int j = 0; j < 8; ++j) {
        out.col[j] = int(e.w.engram_cols[layer_idx][j]);
        out.start[j] = e.w.engram_col_starts[layer_idx][j];
    }
    return true;
}

hm_engine_status_t apply_wo_a(Engine &e, const ModelWeights::LayerW &L, uint32_t rows,
                              const uint16_t *x_bf16, uint16_t *y_bf16) {
    if (!rows) return HM_ENGINE_OK;
    hm_context ctx = ctx_of(e);
    const uint32_t ng = uint32_t(L.n_groups);
    if (L.wo_a_fp8) {
        hm_weights ww{L.wo_a.ptr, L.wo_a_scale.ptr};
        return hm_fp8_ue8m0_grouped_gemm_bf16(ctx, x_bf16, ww, y_bf16, rows, ng,
                                               kOLora, kGroupRows) == HM_OK
                   ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    const uint32_t chunk = std::min<uint32_t>(rows, kApplyWoAChunkRows);
    uint16_t *gx = e.tmp_bf16;
    uint16_t *gy = e.tmp_bf16 + size_t(chunk) * 4096;
    for (uint32_t r0 = 0; r0 < rows; r0 += chunk) {
        uint32_t cnt = std::min(chunk, rows - r0);
        for (uint32_t g = 0; g < ng; ++g) {
            ops::pack_group_cols_bf16(x_bf16 + size_t(r0) * ng * 4096, cnt, ng * 4096, g * 4096,
                                      4096, gx);
            TensorRef group = L.wo_a;
            group.rows = kOLora;
            size_t offset = size_t(g) * kOLora * kGroupRows;
            if (group.is_zip3) {
                group.zip3.sign_mantissa += offset;
                group.zip3.planes += 3 * (offset / 32);
                group.zip3.prefix += offset / 32; // Escape offsets remain matrix-relative.
            } else {
                group.ptr += offset * sizeof(hm_bf16);
            }
            auto st = linear_bf16_to_bf16(e, gx, group, nullptr, cnt, gy);
            if (st != HM_ENGINE_OK) return st;
            ops::scatter_group_cols_bf16(gy, cnt, 1024, g * 1024, ng * 1024,
                                         y_bf16 + size_t(r0) * ng * 1024);
        }
    }
    return HM_ENGINE_OK;
}

bool EngramPrefetch::Job::wait(unsigned layer) {
    ready[layer].wait(0);
    return ready[layer].load() > 0;
}

void EngramPrefetch::start(Engine &e, Gather gather) {
    constexpr size_t columns = size_t(kMaxRows)*8;
    gathered.resize(columns);
    for (auto &job : jobs) {
        for (unsigned i = 0; i < 2; ++i) {
            job.ids[i].resize(columns);
            job.payloads[i].resize(columns*HM_ENGRAM_ROW_SLOT_BYTES);
        }
    }
    worker = std::thread([this, &e, gather] {
        for (;;) {
            request.wait(0);
            const auto rows = request.load();
            if (rows == UINT32_MAX) return;
            auto &job = jobs[current];
            bool ok = true;
            for (int li = 0; li < 2; ++li) {
                ok = ok && gather(e.eng_reader[li], e.eng_tier0[li], e.eng_tier1[li],
                                  job.ids[li].data(), rows, gathered.data(), 0) == HM_TRANSPORT_OK;
                if (ok) {
                    auto *dst = job.payloads[li].data();
                    for (size_t i = 0; i < size_t(rows)*8; ++i)
                        std::memcpy(dst+i*HM_ENGRAM_ROW_SLOT_BYTES, gathered[i].payload,
                                    HM_ENGRAM_ROW_SLOT_BYTES);
                }
                job.ready[li].store(ok ? 1 : -1);
                job.ready[li].notify_one();
            }
            request.store(0);
            request.notify_one();
        }
    });
}

EngramPrefetch::Job &EngramPrefetch::next() {
    if (auto rows = request.load()) request.wait(rows);
    current ^= 1;
    auto &job = jobs[current];
    for (auto &status : job.ready) status.store(0);
    return job;
}

void EngramPrefetch::post(uint32_t rows) {
    request.store(rows);
    request.notify_one();
}

void EngramPrefetch::stop() {
    if (!worker.joinable()) return;
    if (auto rows = request.load()) request.wait(rows);
    post(UINT32_MAX);
    worker.join();
    request.store(0);
}

hm_engine_status_t apply_engram(Engine &e, int layer_idx, const TensorRef &wkv,
                                const TensorRef &wkv_scale, const TensorRef &qw,
                                const TensorRef &kw, uint32_t rows,
                                const uint16_t *x_in, uint16_t *y_out,
                                EngramPrefetch::Job &prefetch, uint32_t base) {
    if (!e.eng_reader[layer_idx]) return HM_ENGINE_E_LOAD;
    if (!prefetch.wait(layer_idx)) return HM_ENGINE_E_LOAD;
    const uint8_t *all_payloads = prefetch.payloads[layer_idx].data() + size_t(base)*8*HM_ENGRAM_ROW_SLOT_BYTES;
    const uint32_t chunk = kEngramChunkRows;
    const bool overlap = rows > chunk && e.pingpong;
    auto gate = [&](unsigned first, unsigned count) {
        ops::engram_gate(x_in + size_t(first)*kHcDim, e.eng_kv_bf16, bf_ptr(qw), bf_ptr(kw),
                         e.row_mask_dev+base+first, count, y_out + size_t(first)*kHcDim);
    };
    for (uint32_t r0 = 0; r0 < rows; r0 += chunk) {
        uint32_t cnt = std::min(chunk, rows - r0);
        if (hipMemcpyAsync(e.eng_payload_dev,
                           all_payloads + size_t(r0) * 8 * HM_ENGRAM_ROW_SLOT_BYTES,
                           size_t(cnt * 8) * HM_ENGRAM_ROW_SLOT_BYTES, hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::dequant_engram_rows(e.eng_payload_dev, e.eng_embed, cnt);
        hm_context ctx = ctx_of(e);
        hm_weights ww{wkv.ptr, wkv_scale.ptr};
        hm_status_t st = hm_fp8_ue8m0_gemm_wmma_bf16(ctx, e.eng_embed, ww, e.tmp_f32, HM_FP32, cnt,
                                                     25600, 2048);
        if (st != HM_OK) return HM_ENGINE_E_HIP;
        if (!overlap) {
            auto status = allreduce_f32_to_bf16(e,e.tmp_f32,e.eng_kv_bf16,cnt*25600);
            if (status != HM_ENGINE_OK) return status;
            gate(r0,cnt);
            continue;
        }
        // The next GEMM is already queued when finish drains the previous
        // result. The stream copies this chunk to the worker before reusing tmp_f32.
        OutputReduction reduction;
        auto status = reduction.begin(e,cnt*25600,true,true);
        if (status == HM_ENGINE_OK) status = reduction.finish(e,e.tmp_f32,e.eng_kv_bf16,nullptr);
        if (status != HM_ENGINE_OK) return status;
        if (r0) gate(r0-chunk,chunk);
        if (r0+cnt == rows) {
            status = drain_reduction(e);
            if (status != HM_ENGINE_OK) return status;
            gate(r0,cnt);
        }
    }
    return HM_ENGINE_OK;
}

/* ------------------------------ sampling -------------------------------- */
static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

hm_engine_status_t readback_args(Engine &e, uint32_t rows) {
    // The last kernel folds the stream's device error into the first token.
    auto stream = static_cast<hipStream_t>(e.stream);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(e.arg_host_buf, e.tmp_u32, size_t(rows) * 8, hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        !sync_producer(e,rows) || e.arg_host_buf[0] == kPickError)
        return HM_ENGINE_E_HIP;
    return HM_ENGINE_OK;
}

hm_engine_status_t readback_pick(Engine &e, uint32_t *chosen) {
    auto st = readback_args(e, 1);
    if (st != HM_ENGINE_OK) return st;
    float score;
    std::memcpy(&score, e.arg_host_buf + 1, sizeof(score));
    return inline_pick_batch(e, &score, e.arg_host_buf, 1, chosen);
}

hm_engine_status_t greedy_verify_picks(Engine &e, const StepPlan &plan, uint32_t remaining,
                                       uint32_t eos) {
    const uint32_t rows = uint32_t(plan.rows.size());
    const uint32_t limit = std::min(rows, remaining);
    auto &out = e.emitted_buf;
    out.resize(limit);
    for (uint32_t off = 0; off < limit; off += kInlinePicks) {
        const uint32_t n = std::min(kInlinePicks, limit - off);
        float scores[kInlinePicks];
        std::memcpy(scores, e.arg_host_buf + rows + off, n * sizeof(float));
        auto st = inline_pick_batch(e, scores, e.arg_host_buf + off, n, out.data() + off);
        if (st != HM_ENGINE_OK) return st;
        // A mismatch emits the target token. Never exchange the next batch after rejection.
        for (uint32_t r = off; r < off + n; ++r) {
            if ((r + 1 < rows && out[r] != plan.spec_drafts[r]) || (eos && out[r] == eos)) {
                out.resize(r + 1);
                return HM_ENGINE_OK;
            }
        }
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t sample_row(Engine &e, const float *local_logits, uint32_t n_local,
                              uint32_t col_off, const SampleParams &sp, uint64_t step_id,
                              uint32_t seq_id, uint32_t emit_index, uint32_t *token_out) {
    if (e.cfg.rank > 2) return HM_ENGINE_E_RDMA;
    uint64_t seed = mix64(sp.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq_id) << 32) ^
                          emit_index);
    if (!(sp.temperature > 0.f)) {
        ops::logits_local_argmax(local_logits, 1, n_local, col_off, e.tmp_u32,
                                 reinterpret_cast<float *>(e.tmp_u32 + 1));
        return readback_pick(e, token_out);
    }
    bool filtered = sp.top_k > 0 || (sp.top_p > 0.f && sp.top_p < 1.f);
    if (!filtered) {
        float inv = 1.f / std::max(sp.temperature, 1e-5f);
        uint64_t counter = seed ^ (uint64_t(emit_index) * 0x517cc1b727220a95ULL);
        ops::logits_local_gumbel(local_logits, 1, n_local, col_off, inv, sp.seed, counter,
                                 e.cfg.rank, e.tmp_u32, reinterpret_cast<float *>(e.tmp_u32 + 1));
        return readback_pick(e, token_out);
    }
    /* Top-k / top-p: exact global distribution via a full-vocab allreduce. */
    auto &full = e.p_raw_buf;
    hm_engine_status_t st = gather_full_logits(e, local_logits, n_local, col_off, full.data());
    if (st != HM_ENGINE_OK) return st;
    Rng rng(mix64(sp.seed ^ (step_id << 1) ^ (uint64_t(seq_id) << 20) ^ emit_index));
    uint32_t tok = sample_logits(full.data(), kVocab, sp.temperature, sp.top_k, sp.top_p, rng);
    uint32_t agreed = 0;
    const float score = 0.f;
    st = inline_pick_batch(e, &score, &tok, 1, &agreed);
    if (st != HM_ENGINE_OK) return st;
    if (agreed != tok) return HM_ENGINE_E_PROTOCOL;
    *token_out = tok;
    return HM_ENGINE_OK;
}

/* ---------------------------- attention layer --------------------------- */
static int source_enum(int layer) {
    int owner = kv_owner(layer);
    switch (owner) {
    case 2: return HM_SOURCE_2;
    case 8: return HM_SOURCE_8;
    case 14: return HM_SOURCE_14;
    default: return HM_SOURCE_20;
    }
}
static int index_source_enum(int layer) {
    if (layer <= 20) return source_enum(layer);
    return HM_SOURCE_20;
}

static hm_engine_status_t ensure_pages(Engine &e, SeqState &seq, unsigned p0, unsigned cnt) {
    for (uint32_t logical = p0/kWindow; logical <= (p0+cnt-1)/kWindow; ++logical) {
        if (logical >= uint32_t(kPageTableStride)) return HM_ENGINE_E_CAPACITY;
        if (seq.pages[logical] == UINT32_MAX) {
            uint32_t phys = acquire_page(e);
            if (phys == UINT32_MAX) return HM_ENGINE_E_CAPACITY;
            seq.pages[logical] = phys;
            ops::store_u32(
                e.page_table_dev + size_t(seq.slot) * kPageTableStride + logical, phys);
        }
    }
    return HM_ENGINE_OK;
}

// Above 16 rows the dense library switches from four FMA chains to WMMA.
// Merge small contiguous runs only up to that boundary, keeping prefill math intact.
static hm_engine_status_t project_compressor(Engine &e, const ModelWeights::LayerW &l,
        const uint16_t *x, std::span<const Run> runs, unsigned cr) {
    for (size_t i = 0; i < runs.size();) {
        unsigned row = runs[i].row0, n = runs[i++].count;
        while (i < runs.size() && n+runs[i].count <= 16) n += runs[i++].count;
        auto *in = x+row*kHidden;
        if (cr == 1) {
            auto st = gather_topk(e,l.comp_wkv,nullptr,in,n,e.comp_in+row*kKVDim,kKVDim);
            if (st != HM_ENGINE_OK) return st;
            continue;
        }
        auto project = [&](const TensorRef &w, float *dst) {
            dst += row*kKVDim;
            if (w.replicated) return linear_bf16_to_f32(e,in,w,n,dst);
            auto st = linear_bf16_to_f32(e,in,w,n,e.tmp_f32);
            if (st != HM_ENGINE_OK) return st;
            ops::fill_zero(dst,n*kKVDim*sizeof(float));
            ops::copy_cols_f32(e.tmp_f32,n,w.rows,w.row_off,kKVDim,dst);
            return allreduce_f32(e,dst,n*kKVDim);
        };
        auto st = project(l.comp_wkv,e.comp_kv_f32);
        if (st != HM_ENGINE_OK) return st;
        st = project(l.comp_wgate,e.comp_gate_f32);
        if (st != HM_ENGINE_OK) return st;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t do_attention_layer(Engine &e, ModelWeights::LayerW &L, int layer,
                                      uint32_t rows, const uint16_t *x_norm,
                                      std::span<const Run> runs,
                                      uint32_t base, const uint16_t **direct,
                                      OutputReduction *reserved) {
    bool graph = reserved != nullptr;
    hm_context ctx = ctx_of(e);
    uint32_t local_heads = L.local_heads;
    int cr = compress_ratio(layer);
    bool kv_src = is_kv_source(layer);
    bool idx_src = is_index_source(layer);
    bool candidate_src = layer == kCandidateLayer;
    bool uses_candidates = layer > kCandidateLayer && idx_src;
    uint32_t src = uint32_t(source_enum(layer));
    uint32_t isrc = uint32_t(index_source_enum(layer));
    /* qr = q_norm(wq_a(x)) */
    hm_engine_status_t st = gather_topk(e, L.wq_a, L.wq_a_fp8 ? &L.wq_a_scale : nullptr, x_norm,
                                        rows, e.qr_full, kQLora);
    if (st != HM_ENGINE_OK) return st;
    if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.qr_full), bf_ptr(L.q_norm),
                        reinterpret_cast<hm_bf16 *>(e.qr_full), rows, kQLora, 1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    st = linear_bf16_to_bf16(e, e.qr_full, L.wq_b, L.wq_b_fp8 ? &L.wq_b_scale : nullptr, rows,
                             e.q_buf);
    if (st != HM_ENGINE_OK) return st;
    /* shared 512-d latent KV + window packed copy */
    st = gather_topk(e, L.wkv, L.wkv_fp8 ? &L.wkv_scale : nullptr, x_norm, rows, e.kv_full, kKVDim);
    if (st != HM_ENGINE_OK) return st;
    if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full), bf_ptr(L.kv_norm),
                        reinterpret_cast<hm_bf16 *>(e.kv_full), rows, kKVDim, 1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    ops::rope_apply(e.kv_full, (e.row_pos_dev + base), rows, kKVDim, kRopeDim, layer, 0);
    // DFly reads the rotated BF16 latent, including its last 64 channels.
    // Stage all candidate rows and publish only the committed span after verification.
    if (e.w.dfly && (layer == 28 || layer == 32 || layer == 36)) {
        auto *dst = e.dfly_staged + (size_t((layer-28)/4)*kMaxRows+base)*kKVDim;
        if (hipMemcpyAsync(dst, e.kv_full, size_t(rows)*kKVDim*2, hipMemcpyDeviceToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
    }
    if (hm_window_kv_quant_fp8(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full), e.packed_qkv, rows) !=
        HM_OK)
        return HM_ENGINE_E_HIP;
    /* indexer q/weights for source layers (only needed when any run exceeds kIndexTopK) */
    bool need_idx_q = false;
    if (idx_src && cr > 0) {
        for (const Run &run : runs) {
            if (run.count && (run.p0 + run.count) / uint32_t(cr) > uint32_t(kIndexTopK)) {
                need_idx_q = true;
                break;
            }
        }
    }
    if (need_idx_q) {
        st = linear_bf16_to_bf16(e, e.qr_full, L.idx_wq_b, &L.idx_wq_b_scale, rows, e.index_q_bf16);
        if (st != HM_ENGINE_OK) return st;
        ops::rope_apply_heads(e.index_q_bf16, (e.row_pos_dev + base), rows, kIndexHeads, kIndexDim,
                              kRopeDim, layer);
        ops::pack_q_index(e.index_q_bf16, reinterpret_cast<uint8_t *>(e.index_q_packed), rows);
        /* weights_proj returns BF16 then is multiplied by 1/64 (exact exponent shift). */
        uint16_t *tmp = e.tmp_bf16;
        st = linear_bf16_to_bf16(e, x_norm, L.idx_wproj, nullptr, rows, tmp);
        if (st != HM_ENGINE_OK) return st;
        ops::scale_round_bf16_to_f32(tmp, 1.f / 64.f, e.index_weights, size_t(rows) * kIndexHeads);
        ops::fill_index_lengths((e.row_pos_dev + base), uint32_t(cr), rows, e.index_lengths);
    }
    if (kv_src) {
        st = project_compressor(e,L,x_norm,runs,cr);
        if (st != HM_ENGINE_OK) return st;
    }
    AttentionBatch batch{};
    bool multi = !graph && runs.size() > 1;
    if (multi) {
        uint64_t seen = 0;
        for (const auto &run : runs) {
            if (unsigned(run.seqslot) >= kMaxSeqSlots) return HM_ENGINE_E_PROTOCOL;
            uint64_t bit = uint64_t(1) << run.seqslot;
            if (seen & bit) return HM_ENGINE_E_PROTOCOL;
            seen |= bit;
            if (!batch.append(run,cr)) {
                multi = false;
                break;
            }
        }
    }
    for (const Run &run : runs) {
        int slot = run.seqslot;
        uint32_t p0 = run.p0;
        uint32_t cnt = run.count;
        uint32_t r0 = run.row0;
        SeqState *seq = e.slot_seq[slot];
        auto *checkpoint = seq->capture != kNoPrefix && p0 < seq->prefix_end &&
                           seq->prefix_end <= p0+cnt ? e.prefix_data(seq->capture) : nullptr;
        auto copy_prefix = [&](size_t offset, const void *source, size_t bytes) {
            return hipMemcpyAsync(checkpoint+offset, source, bytes, hipMemcpyDeviceToDevice,
                                  static_cast<hipStream_t>(e.stream)) == hipSuccess;
        };
        uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
        uint32_t w_end = p0 + cnt - 1;
        if (multi) {
            auto &entry = batch.entries[&run-runs.data()];
            entry.save = e.plan.spec_verify && !e.plan.slots[run.slot_index].kind && cnt > 1;
            entry.prefix = checkpoint;
            entry.prefix_end = seq->prefix_end;
        } else if (!graph) {
            uint8_t *ring = e.window_ring +
                            ((size_t(slot) * kLayers + size_t(layer)) * kWindow) * kWindowBytes;
            auto *anchor = e.plan.spec_verify ? spec_window_anchor(e.spec_snap, layer, p0, cnt) : nullptr;
            // Multi-slot rollback packs only the overwritten entries, indexed by batch row.
            auto *save = e.plan.spec_verify && !e.plan.slots[run.slot_index].kind && cnt > 1 && e.plan.slots.size() > 1
                ? e.spec_snap + (size_t(layer)*kWindow + r0)*kWindowBytes : nullptr;
            ops::window_build_temp(e.window_tmp, ring, e.packed_qkv + size_t(r0) * kWindowBytes,
                                   w_start, p0, cnt, anchor, save);
            // At a page boundary the last 128 consecutive rows are in ring order.
            if (checkpoint && !copy_prefix(size_t(layer)*kWindow*kWindowBytes,
                    e.window_tmp + size_t(seq->prefix_end-kWindow-w_start)*kWindowBytes,
                    kWindow*kWindowBytes)) return HM_ENGINE_E_HIP;
            ops::window_ring_update(ring, e.packed_qkv + size_t(r0) * kWindowBytes, p0, cnt);
        }
        uint32_t src_kind = src;
        // All graph shapes but M=1 have an even number of rows, hence a fixed
        // pair count. The M=1 incomplete pair writes only the scratch page.
        unsigned gcount = !cr ? 0 : cr == 1 ? cnt :
            graph ? (cnt+1)/2 : (p0+cnt)/2-p0/2;
        if (cr > 0 && kv_src) {
            if (cr == 1) {
                if (hm_compress(ctx, e.comp_in + r0*kKVDim, nullptr, bf_ptr(L.comp_norm),
                                reinterpret_cast<hm_bf16 *>(e.comp_latent), cnt, 1, 1e-20f) !=
                    HM_OK)
                    return HM_ENGINE_E_HIP;
            } else {
                /* ratio 2: FP32 projections, learned softmax pooling in state */
                float *ck = e.comp_kv_f32+r0*kKVDim, *cg = e.comp_gate_f32+r0*kKVDim;
                int comp_idx = layer == 2 ? 0 : layer == 8 ? 1 : 2;
                if (e.plan.spec_verify && r0 + cnt <= kSpecCompMaxRows)
                    ops::spec_comp_save(
                        spec_comp_save_kv(e.spec_snap, uint32_t(comp_idx)),
                        spec_comp_save_gate(e.spec_snap, uint32_t(comp_idx)), ck, cg, r0, cnt);
                auto *state = e.comp_state + ((size_t(slot)*3 + comp_idx)*4*kKVDim);
                ops::compression_step(ck,cg,cnt,graph ? 0 : p0,graph ? nullptr : state,
                                      graph ? nullptr : state+2*kKVDim,e.comp_kv_pairs,
                                      e.comp_gate_pairs,graph ? e.decode : nullptr,comp_idx);
                if (checkpoint) {
                    // A boundary always ends on the second row of a completed pair.
                    size_t pair = size_t(seq->prefix_end/2-p0/2-1)*2*kKVDim;
                    size_t offset = kSpecSnapWinBytes + size_t(comp_idx)*4*kKVDim*sizeof(float);
                    constexpr size_t bytes = 2*kKVDim*sizeof(float);
                    if (!copy_prefix(offset, e.comp_kv_pairs+pair, bytes) ||
                        !copy_prefix(offset+bytes, e.comp_gate_pairs+pair, bytes)) return HM_ENGINE_E_HIP;
                }
                if (gcount) {
                    if (hm_compress(ctx, e.comp_kv_pairs, e.comp_gate_pairs, bf_ptr(L.comp_norm),
                                    reinterpret_cast<hm_bf16 *>(e.comp_latent), gcount, 2,
                                    1e-20f) != HM_OK)
                        return HM_ENGINE_E_HIP;
                }
            }
        }
        /* Completed-group bookkeeping: positions and index keys / pages. */
        if (gcount && kv_src) {
            if (graph) ops::decode_groups(e,cr,gcount);
            else ops::fill_group_bounds(p0,cr,gcount,e.group_last_dev,e.group_start_dev);
            if (idx_src) {
                /* key from pre-RoPE latent */
                st = linear_bf16_to_bf16(e, e.comp_latent, L.idx_wk, nullptr, gcount, e.comp_key);
                if (st != HM_ENGINE_OK) return st;
                if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.comp_key),
                                    bf_ptr(L.idx_k_norm),
                                    reinterpret_cast<hm_bf16 *>(e.comp_key), gcount, kIndexDim,
                                    1e-20f) != HM_OK)
                    return HM_ENGINE_E_HIP;
                ops::rope_apply(e.comp_key, e.group_start_dev, gcount, kIndexDim, kRopeDim, layer,
                                0);
            }
            ops::rope_apply(e.comp_latent, e.group_start_dev, gcount, kKVDim, kRopeDim, layer, 0);
            if (!graph) {
                st = ensure_pages(e,*seq,p0,cnt);
                if (st != HM_ENGINE_OK) return st;
            }
            if (candidate_src && e.dfly_global_kv)
                ops::dfly_global_kv_store(e, slot, gcount, graph);
            for (uint32_t g0 = 0; g0 < gcount; g0 += kSeqPageTableTmpRows) {
                uint32_t batch = std::min<uint32_t>(kSeqPageTableTmpRows, gcount - g0);
                if (!graph)
                    ops::table_fill_rows(e.seq_page_table_tmp,
                                         e.page_table_dev + size_t(slot)*kPageTableStride,
                                         batch, kPageTableStride, ops::used_pages(p0+cnt));
                hm_kv_pages pages{e.kv_pages,e.seq_page_table_tmp,
                                  graph ? ops::kDecodePages : uint32_t(kPageTableStride),
                                  e.kv_page_slot_count+unsigned(graph),src};
                if (hm_kv_pack_pages(ctx, pages, e.group_last_dev + g0,
                                     reinterpret_cast<const hm_bf16 *>(e.comp_latent) +
                                         size_t(g0) * kKVDim,
                                     reinterpret_cast<const hm_bf16 *>(e.comp_key) +
                                         size_t(g0) * kIndexDim,
                                     batch) != HM_OK)
                    return HM_ENGINE_E_HIP;
            }
        }
        if (graph) {
            // All short-context keys are in identity order. Mask unused columns
            // with -1 exactly as in the final partial tile of eager attention.
            int stage = e.w.dfly && (layer == 28 || layer == 32 || layer == 36) ? (layer-28)/4 : -1;
            ops::decode_gather(e,layer,src,cnt,stage);
            hm_attention pa{};
            pa.q = e.q_buf;
            pa.kv = e.attn_kv;
            pa.indices = e.attn_idx_batch;
            pa.positions = e.row_pos_dev;
            pa.sink = f32_ptr(L.sink);
            pa.output = e.attn_packed;
            pa.m = cnt;
            pa.heads = local_heads;
            pa.width = decode_width(cr);
            pa.n = pa.width+cnt-1;
            pa.layer = layer;
            if (hm_sparse_mla(ctx,pa) != HM_OK) return HM_ENGINE_E_HIP;
            continue;
        }
        /* Indexer scoring for this slot's query rows */
        if (idx_src && cnt) {
            uint32_t p_last = p0 + cnt - 1;
            uint32_t n = cr > 0 ? (p_last + 1) / uint32_t(cr) : 0;
            if (n <= uint32_t(kIndexTopK)) {
                ops::fill_identity_topk(
                    (e.row_pos_dev + base) + r0, uint32_t(cr), cnt,
                    e.topk_pos + size_t(base + r0) * kIndexTopK,
                    candidate_src ? (e.cand_ids + size_t(base + r0) * kCandidateBlocks) : nullptr);
            } else {
                const uint32_t m_chunk = index_chunk_rows(n, uses_candidates);
                if (!m_chunk) return HM_ENGINE_E_CAPACITY;
                for (uint32_t off = 0; off < cnt; off += m_chunk) {
                    uint32_t m = std::min(m_chunk, cnt - off);
                    uint32_t base_row = r0 + off;
                    ops::table_fill_rows(e.seq_page_table_tmp,
                                         e.page_table_dev + size_t(slot) * kPageTableStride, m,
                                         kPageTableStride, ops::used_pages(p_last+1));
                    hm_index ip{};
                    ip.q = reinterpret_cast<const uint8_t *>(e.index_q_packed) + size_t(base_row) * 32 * 68;
                    ip.weights = e.index_weights + size_t(base_row) * kIndexHeads;
                    ip.lengths = e.index_lengths + base_row;
                    ip.candidates = nullptr;
                    ip.logits = e.index_logits;
                    ip.m = m;
                    ip.n = n;
                    ip.pages = hm_kv_pages{e.kv_pages, e.seq_page_table_tmp,
                                           uint32_t(kPageTableStride), e.kv_page_slot_count, isrc};
                    ip.candidate_ids = uses_candidates
                        ? (e.cand_ids + size_t(base + base_row) * kCandidateBlocks)
                        : nullptr;
                    if (hm_index_iu8(ctx, ip) != HM_OK) return HM_ENGINE_E_HIP;
                    hm_selection sel{};
                    sel.logits = e.index_logits;
                    sel.lengths = ip.lengths;
                    sel.candidate_ids = ip.candidate_ids;
                    sel.positions = reinterpret_cast<int32_t *>(e.topk_pos + size_t(base + base_row) * kIndexTopK);
                    sel.blocks = nullptr;
                    sel.block_ids = candidate_src ? (e.cand_ids + size_t(base + base_row) * kCandidateBlocks)
                                                  : nullptr;
                    sel.m = m;
                    sel.n = n;
                    sel.scratch = e.index_scratch;
                    sel.scratch_bytes = e.index_scratch_bytes;
                    if (hm_select_tiled(ctx, sel) != HM_OK) return HM_ENGINE_E_HIP;
                }
            }
        }
        if (e.w.dfly && (layer == 28 || layer == 32 || layer == 36)) {
            const uint32_t stage = (layer - 28) / 4;
            if (checkpoint && !copy_prefix(kPrefixDraftOffset+kHidden*2+stage*kIndexTopK*4,
                    e.topk_pos + size_t(base+r0+seq->prefix_end-p0-1)*kIndexTopK, kIndexTopK*4))
                return HM_ENGINE_E_HIP;
            const bool verify = e.plan.spec_verify;
            uint32_t first = base + r0 + (verify ? 0 : cnt - 1);
            auto *dest = verify ? e.dfly_topk_save + (stage*kSpecCompMaxRows+first)*kIndexTopK
                                : seq->dfly_prev_topk + stage * kIndexTopK;
            if (hipMemcpyAsync(dest, e.topk_pos + size_t(first)*kIndexTopK,
                               size_t(verify ? cnt : 1)*kIndexTopK*4, hipMemcpyDeviceToDevice,
                               static_cast<hipStream_t>(e.stream)) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        if (multi) continue;
        // Unpack each key once. Queries keep their causal window and original top-k order.
        uint32_t n_run = cr > 0 ? (w_end + 1) / uint32_t(cr) : 0;
        uint32_t win_span = w_end - w_start + 1;
        uint32_t total_width = win_span + n_run;
        if (cnt > 1 && cnt <= kAttnBatchRows && total_width <= kAttnBatchWidth) {
            ops::attention_kv_build(e.window_tmp, win_span, e.kv_pages,
                                    e.page_table_dev + size_t(slot) * kPageTableStride,
                                    e.kv_page_slot_count, src_kind, nullptr, n_run,
                                    e.attn_kv, e.attn_idx);
            uint32_t stride = std::min<uint32_t>(w_end + 1, kWindow) +
                              std::min<uint32_t>(n_run, kIndexTopK);
            const auto *picks = n_run > kIndexTopK ? e.topk_pos + size_t(base+r0)*kIndexTopK : nullptr;
            ops::shared_kv_indices(e.attn_idx_batch, e.row_pos_dev + base + r0, cnt, stride,
                                   w_start, win_span, uint32_t(cr), picks, e.attn_idx);
            hm_attention pa{};
            pa.q = reinterpret_cast<const hm_bf16 *>(e.q_buf + size_t(r0) * local_heads * kHeadDim);
            pa.kv = reinterpret_cast<const hm_bf16 *>(e.attn_kv);
            pa.indices = e.attn_idx_batch;
            pa.positions = (e.row_pos_dev + base) + r0;
            pa.sink = reinterpret_cast<const float *>(L.sink.ptr);
            pa.tree = nullptr;
            pa.output = e.attn_packed + size_t(r0) * local_heads * kWindowBytes;
            pa.m = cnt;
            pa.heads = local_heads;
            pa.width = stride;
            pa.n = total_width;
            pa.layer = layer;
            pa.tree_start = 0;
            if (hm_sparse_mla(ctx, pa) != HM_OK) return HM_ENGINE_E_HIP;
        } else if (cnt > 1) {
            uint16_t *kv_batch = e.tmp_bf16;
            for (uint32_t off = 0; off < cnt;) {
                const LongKvBatch batch(p0 + off, cnt - off, uint32_t(cr));
                ops::attention_kv_build_batch(
                    e.window_tmp + size_t(batch.window_start - w_start) * kWindowBytes, batch,
                    e.kv_pages, e.page_table_dev + size_t(slot) * kPageTableStride,
                    e.kv_page_slot_count, src_kind,
                    reinterpret_cast<const int32_t *>(e.topk_pos + size_t(base + r0 + off) * kIndexTopK),
                    kv_batch, e.attn_idx_batch);
                hm_attention pa{};
                pa.q = reinterpret_cast<const hm_bf16 *>(
                    e.q_buf + size_t(r0 + off) * local_heads * kHeadDim);
                pa.kv = reinterpret_cast<const hm_bf16 *>(kv_batch);
                pa.indices = e.attn_idx_batch;
                pa.positions = (e.row_pos_dev + base) + r0 + off;
                pa.sink = reinterpret_cast<const float *>(L.sink.ptr);
                pa.tree = nullptr;
                pa.output = e.attn_packed + size_t(r0 + off) * local_heads * kWindowBytes;
                pa.m = batch.rows;
                pa.heads = local_heads;
                pa.width = batch.stride;
                pa.n = batch.slots();
                pa.layer = layer;
                pa.tree_start = 0;
                if (hm_sparse_mla(ctx, pa) != HM_OK) return HM_ENGINE_E_HIP;
                off += batch.rows;
            }
        } else {
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t r = r0 + i;
                uint32_t pos = p0 + i;
                uint32_t n_row = cr > 0 ? (pos + 1) / uint32_t(cr) : 0;
                uint32_t topk_n = std::min<uint32_t>(uint32_t(kIndexTopK), n_row);
                uint32_t win_start = pos >= uint32_t(kWindow - 1) ? pos - uint32_t(kWindow - 1) : 0;
                uint32_t win_count = pos - win_start + 1;
                const uint8_t *wptr = e.window_tmp +
                                      size_t(win_start - w_start) * kWindowBytes;
                const int32_t *topk = topk_n
                    ? reinterpret_cast<const int32_t *>(e.topk_pos + size_t(base + r) * kIndexTopK)
                    : nullptr;
                ops::attention_kv_build(wptr, win_count, e.kv_pages,
                                        e.page_table_dev + size_t(slot) * kPageTableStride,
                                        e.kv_page_slot_count, src_kind, topk, topk_n, e.attn_kv,
                                        e.attn_idx);
                hm_attention pa{};
                pa.q = reinterpret_cast<const hm_bf16 *>(e.q_buf + size_t(r) * local_heads * kHeadDim);
                pa.kv = reinterpret_cast<const hm_bf16 *>(e.attn_kv);
                pa.indices = e.attn_idx;
                pa.positions = (e.row_pos_dev + base) + r;
                pa.sink = reinterpret_cast<const float *>(L.sink.ptr);
                pa.tree = nullptr;
                pa.output = e.attn_packed + size_t(r) * local_heads * kWindowBytes;
                pa.m = 1;
                pa.heads = local_heads;
                pa.width = win_count + topk_n;
                pa.n = win_count + topk_n;
                pa.layer = layer;
                pa.tree_start = 0;
                if (hm_sparse_mla(ctx, pa) != HM_OK) return HM_ENGINE_E_HIP;
            }
        }
    }
    if (multi) {
        ops::attention_kv_build_multi(e,batch,layer,src,cr,base);
        hm_attention pa{};
        pa.q = e.q_buf;
        pa.kv = e.attn_kv;
        pa.indices = e.attn_idx_batch;
        pa.positions = e.row_pos_dev+base;
        pa.sink = f32_ptr(L.sink);
        pa.output = e.attn_packed;
        pa.m = rows;
        pa.heads = local_heads;
        pa.width = batch.width;
        pa.n = batch.keys;
        pa.layer = layer;
        if (hm_sparse_mla(ctx,pa) != HM_OK) return HM_ENGINE_E_HIP;
    }
    /* grouped O (V5 FP8 GEMV/WMMA) and TP BF16-wire allreduce */
    ops::unpack_fp8_rows(e.attn_packed, e.q_buf, rows * local_heads);
    uint16_t *wo_a_out = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e, L, rows, e.q_buf, wo_a_out);
    if (st != HM_ENGINE_OK) return st;
    OutputReduction local;
    auto &reduction = reserved ? *reserved : local;
    if (!reserved) {
        st = reduction.begin(e, rows * kHidden, false, !direct);
        if (st != HM_ENGINE_OK) return st;
    }
    auto *out = e.attn_out_x + size_t(base)*kHidden;
    st = linear_bf16_to_bf16(e, wo_a_out, L.wo_b, L.wo_b_fp8 ? &L.wo_b_scale : nullptr,
                             rows, reduction.dest(out));
    if (st != HM_ENGINE_OK) return st;
    if (reserved) return HM_ENGINE_OK;
    if (!direct || reduction.slot.tx) return reduction.finish(e, out, out, direct);
    if (direct) *direct = out;
    return allreduce_bf16_inplace(e, out, rows * kHidden);
}

/* ------------------------------- FFN ------------------------------------ */
static hm_engine_status_t do_ffn_grouped(Engine &e, ModelWeights::LayerW &L, uint32_t rows,
                                         const uint16_t *x_norm, uint32_t experts, uint32_t topk) {
    hm_context ctx = ctx_of(e);
    const uint32_t inter = kMoeInter / 3;
    if (experts > uint32_t(kExperts) || topk > uint32_t(kTopK)) return HM_ENGINE_E_INVALID;
    hipStream_t stream = static_cast<hipStream_t>(e.stream);
    const size_t nroute = size_t(rows) * topk;
    if (hipMemcpyAsync(e.host_gate_ids, e.gate_ids, nroute * 4, hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(e.host_gate_routes, e.gate_routes, nroute * 4, hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    for (size_t i = 0; i < nroute; ++i)
        if (e.host_gate_ids[i] >= experts) return HM_ENGINE_E_INVALID;
    uint32_t offsets[kExperts + 1];
    uint32_t cursor[kExperts];
    moe_bucket_fill(e.host_gate_ids, e.host_gate_routes, rows, topk, experts, offsets, cursor,
                    e.host_job_rows, e.host_job_routes);
    /* gate_logits is dead after routing and holds rows*experts >= 2*rows*topk floats. */
    uint32_t *job_rows = reinterpret_cast<uint32_t *>(e.gate_logits);
    float *job_routes = e.gate_logits + size_t(rows) * topk;
    if (hipMemcpyAsync(job_rows, e.host_job_rows, nroute * 4, hipMemcpyHostToDevice, stream) !=
            hipSuccess ||
        hipMemcpyAsync(job_routes, e.host_job_routes, nroute * 4, hipMemcpyHostToDevice,
                       stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    ops::fill_zero(e.moe_f32, size_t(rows) * kHidden * 4);
    // Keep the image-expert chunk boundaries: a one-row tail uses GEMV instead of WMMA.
    const size_t staging = std::min<size_t>(e.tmp_bf16_bytes, 32u << 20);
    uint32_t chunk_cap = uint32_t(staging / (2 * size_t(kHidden) * 2 + 2 * size_t(inter) * 2));
    uint32_t sh_cap = uint32_t(staging / (2 * size_t(inter) * 2 + size_t(kHidden) * 2));
    if (!chunk_cap || !sh_cap) return HM_ENGINE_E_CAPACITY;
    /* Routed experts ascending so per-token FP32 accumulation is rank-identical. */
    for (uint32_t ex = 0; ex < experts; ++ex) {
        uint32_t start = offsets[ex], end = offsets[ex + 1];
        for (uint32_t off = start; off < end; off += chunk_cap) {
            uint32_t c = std::min<uint32_t>(chunk_cap, end - off);
            uint16_t *gbuf = e.tmp_bf16;
            uint16_t *gate = gbuf + size_t(c) * kHidden;
            uint16_t *up = gate + size_t(c) * inter;
            uint16_t *down = up + size_t(c) * inter;
            ops::gather_rows_bf16(x_norm, kHidden, job_rows + off, c, gbuf);
            const hm_expert &E = L.experts[ex];
            if (hm_mxfp4_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(gbuf), E.w1, gate,
                                        HM_BF16, c, inter, kHidden) != HM_OK ||
                hm_mxfp4_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(gbuf), E.w3, up,
                                        HM_BF16, c, inter, kHidden) != HM_OK)
                return HM_ENGINE_E_HIP;
            ops::swiglu_bf16(gate, up, job_routes + off, c, inter, gate);
            if (hm_mxfp4_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(gate), E.w2, down,
                                        HM_BF16, c, kHidden, inter) != HM_OK)
                return HM_ENGINE_E_HIP;
            ops::scatter_add_rows_bf16_to_f32(down, kHidden, job_rows + off, c, e.moe_f32);
        }
    }
    /* Shared FP8 expert last: matches reference accumulation order. */
    hm_weights w1{L.sh_w1.ptr, L.sh_s1.ptr}, w3{L.sh_w3.ptr, L.sh_s3.ptr},
        w2{L.sh_w2.ptr, L.sh_s2.ptr};
    for (uint32_t r0 = 0; r0 < rows; r0 += sh_cap) {
        uint32_t c = std::min<uint32_t>(sh_cap, rows - r0);
        uint16_t *sh_gate = e.tmp_bf16;
        uint16_t *sh_up = sh_gate + size_t(c) * inter;
        uint16_t *sh_out = sh_up + size_t(c) * inter;
        const uint16_t *xin = x_norm + size_t(r0) * kHidden;
        if (hm_fp8_ue8m0_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(xin), w1, sh_gate,
                                        HM_BF16, c, inter, kHidden) != HM_OK ||
            hm_fp8_ue8m0_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(xin), w3, sh_up,
                                        HM_BF16, c, inter, kHidden) != HM_OK)
            return HM_ENGINE_E_HIP;
        ops::swiglu_bf16(sh_gate, sh_up, nullptr, c, inter, sh_gate);
        if (hm_fp8_ue8m0_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(sh_gate), w2,
                                        sh_out, HM_BF16, c, kHidden, inter) != HM_OK)
            return HM_ENGINE_E_HIP;
        ops::scatter_add_rows_bf16_to_f32(sh_out, kHidden, nullptr, c,
                                          e.moe_f32 + size_t(r0) * kHidden);
    }
    return HM_ENGINE_OK;
}

static hm_engine_status_t do_ffn(Engine &e, ModelWeights::LayerW &L, uint32_t rows,
                                 const uint16_t *x_norm, uint32_t base, const uint16_t **direct,
                                 OutputReduction *reserved) {
    hm_context ctx = ctx_of(e);
    uint32_t experts = L.experts_count;
    uint32_t topk = L.moe_topk;
    float *logits = e.gate_logits;
    if (L.gate_w.replicated) {
        if (L.gate_w.dtype == DType::F8) {
            /* MTP gate is BF16 in all published shards; keep a fail-closed path. */
            return HM_ENGINE_E_LOAD;
        }
        hm_engine_status_t st = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, logits);
        if (st != HM_ENGINE_OK) return st;
    } else {
        float *local = e.coll_f32;
        auto ghs = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, local);
        if (ghs != HM_ENGINE_OK) return ghs;
        ops::fill_zero(logits, size_t(rows) * experts * 4);
        ops::copy_cols_f32(local, rows, L.gate_rows, L.gate_off, experts, logits);
        hm_engine_status_t st = allreduce_f32(e, logits, rows * experts);
        if (st != HM_ENGINE_OK) return st;
    }
    OutputReduction local;
    auto &reduction = reserved ? *reserved : local;
    if (!reserved && !e.plan.n_image_rows) {
        auto status = reduction.begin(e, rows * kHidden, true, !direct);
        if (status != HM_ENGINE_OK) return status;
    }
    float *partial = reduction.dest(e.moe_f32);
    if (experts == kExperts && topk == kTopK) {
        if (!L.experts_dev) return HM_ENGINE_E_HIP;
        if (rows >= e.grouped_min && e.plan.n_image_rows == 0) {
            /* Zero-sync GPU routing + fused grouped MXFP4/FP8 MoE prefill. */
            for (uint32_t r0 = 0; r0 < rows; r0 += kMoeGroupedMaxRows) {
                uint32_t cnt = std::min<uint32_t>(kMoeGroupedMaxRows, rows - r0);
                if (hm_moe_route_topk6_fp32(ctx, logits + size_t(r0) * experts, L.gate_bias_all,
                                            e.gate_ids, e.gate_routes, e.moe_counts, e.moe_offsets,
                                            e.moe_jobs, cnt, experts) != HM_OK)
                    return HM_ENGINE_E_HIP;
                hm_moe_grouped gp{};
                gp.x = reinterpret_cast<const hm_bf16 *>(x_norm + size_t(r0) * kHidden);
                gp.expert = L.experts_dev;
                gp.offsets = e.moe_offsets;
                gp.jobs = e.moe_jobs;
                gp.routes = e.gate_routes;
                gp.scratch = e.moe_grouped_scratch;
                gp.scratch_bytes = e.moe_grouped_scratch_bytes;
                gp.y = partial + size_t(r0) * kHidden;
                gp.m = cnt;
                gp.k = kHidden;
                gp.hidden = kMoeInter / 3;
                gp.experts = experts;
                if (hm_moe_grouped_prefill(ctx, gp) != HM_OK) return HM_ENGINE_E_HIP;
            }
        } else if (rows >= e.grouped_min) {
            ops::moe_route(logits, L.gate_bias_all, L.gate_bias_vl_all, e.row_kind_dev, rows,
                           experts, topk, e.gate_ids, e.gate_routes);
            hm_engine_status_t gst = do_ffn_grouped(e, L, rows, x_norm, experts, topk);
            if (gst != HM_ENGINE_OK) return gst;
        } else {
            ops::moe_route(logits, L.gate_bias_all, L.gate_bias_vl_all, e.row_kind_dev, rows,
                           experts, topk, e.gate_ids, e.gate_routes);
            for (uint32_t r0 = 0; r0 < rows; r0 += kDedupChunkRows) {
                uint32_t cnt = std::min(kDedupChunkRows, rows - r0);
                if (cnt > 1) {
                    hm_moe_dedup md{x_norm + size_t(r0)*kHidden, L.experts_dev, nullptr, nullptr, nullptr,
                                    e.gate_ids + size_t(r0)*topk, e.gate_routes + size_t(r0)*topk,
                                    e.moe_dedup_scratch, e.moe_dedup_bytes, partial + size_t(r0)*kHidden,
                                    cnt, kHidden, kMoeInter/3, experts, topk};
                    if (hm_moe_decode_dedup(ctx, md) != HM_OK) return HM_ENGINE_E_HIP;
                    continue;
                }
                hm_moe p{};
                p.x = reinterpret_cast<const hm_bf16 *>(x_norm + size_t(r0) * kHidden);
                p.expert = L.experts_dev;
                p.ids = e.gate_ids + size_t(r0) * topk;
                p.routes = e.gate_routes + size_t(r0) * topk;
                p.groups = e.moe_groups;
                p.y = partial + size_t(r0) * kHidden;
                p.m = cnt;
                p.k = kHidden;
                p.hidden = kMoeInter / 3;
                p.experts = experts;
                p.poll_limit = 10000000u;
                hm_status_t mst = hm_moe_persistent_fast(ctx, p, e.moe_coop_blocks);
                if (mst != HM_OK) return HM_ENGINE_E_HIP;
            }
        }
    } else {
        return HM_ENGINE_E_INVALID; /* only the 40-layer backbone runs this path */
    }
    auto *out = e.ffn_out_x + size_t(base)*kHidden;
    if (reserved) return HM_ENGINE_OK;
    if (!direct || reduction.slot.tx) return reduction.finish(e, partial, out, direct);
    if (direct) *direct = out;
    return allreduce_f32_to_bf16(e, partial, out, rows * kHidden);
}

static int graph_shape(const Engine &e, unsigned rows, std::span<const Run> runs) {
    if (!e.hip_graphs || runs.size() != 1 || e.plan.slots.size() != 1 ||
        e.plan.slots.front().kind || e.plan.n_image_rows || e.plan.spec_verify != (rows > 1) ||
        e.slot_seq[runs.front().seqslot]->capture != kNoPrefix) return -1;
    int shape = decode_shape(rows,runs.front().p0);
    if (shape < 0) return -1;
    // A sharded HC, Q/KV, compressor or router would introduce a host collective.
    for (int layer = 0; layer < kLayers; ++layer) {
        const auto &l = e.w.layers[layer];
        if (!l.hc_attn_fn.replicated || !l.hc_ffn_fn.replicated || !l.gate_w.replicated ||
            !l.wq_a.replicated || !l.wkv.replicated ||
            (is_kv_source(layer) && (!l.comp_wkv.replicated ||
                (compress_ratio(layer) == 2 && !l.comp_wgate.replicated)))) return -1;
    }
    return shape;
}

static hm_engine_status_t target_layers(Engine &e, uint32_t rows, std::span<const Run> runs,
                                         EngramPrefetch::Job &prefetch) {
    bool split = split_prefill(e,rows);
    int shape = graph_shape(e,rows,runs);
    if (shape >= 0) {
        const auto &run = runs.front();
        auto &seq = *e.slot_seq[run.seqslot];
        auto st = ensure_pages(e,seq,run.p0,rows);
        if (st != HM_ENGINE_OK) return st;
        DecodeState d(run.p0,rows);
        d.table = e.page_table_dev + size_t(seq.slot)*kPageTableStride;
        d.ring = e.window_ring + size_t(seq.slot)*kSpecSnapWinBytes;
        d.state = e.comp_state + size_t(seq.slot)*3*4*kKVDim;
        d.picks = seq.dfly_prev_topk;
        // Pinned staging is next used by the head, after the layer reductions.
        static_assert(sizeof(d) <= 2*kSpecMaxRows*sizeof(uint32_t));
        std::memcpy(e.arg_host_buf,&d,sizeof(d));
        if (hipMemcpyAsync(e.decode,e.arg_host_buf,sizeof(d),hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
    }
    PrefillSchedule schedule{rows, split ? 2u : 1u};
    struct State {
        uint16_t *cur, *nxt;
        Run part;
        std::span<const Run> runs;
    } state[2];
    for (uint32_t b = 0; b < schedule.batches; ++b) {
        auto &s = state[b];
        uint32_t start = schedule.begin(b);
        s.cur = e.h_bf16 + size_t(start)*kHcDim;
        s.nxt = e.h_bf16_b + size_t(start)*kHcDim;
        if (!split) s.runs = runs;
        else {
            s.part = {0, 0, schedule.count(b), runs.front().p0 + start, runs.front().seqslot};
            s.runs = {&s.part,1};
        }
    }
    auto post = [&](uint32_t b, bool ffn, const uint16_t *result) {
        auto &s = state[b];
        auto *mix = (ffn ? e.hc_ffn24 : e.hc_attn24) + schedule.begin(b)*24;
        ops::hc_post(result, s.cur, mix, schedule.count(b), s.nxt);
        std::swap(s.cur, s.nxt);
    };
    // A writes its layer's cache before B reads it on the same stream. Acquiring B's
    // collective drains A into its own activation range before A needs that result.
    auto ctx = ctx_of(e);
    auto status = schedule.execute([&](int layer, bool ffn, uint32_t b) -> hm_engine_status_t {
        auto &s = state[b];
        auto &L = e.w.layers[layer];
        uint32_t base = schedule.begin(b), n = schedule.count(b);
        if (split && (ffn || layer))
            post(b, !ffn, (ffn ? e.attn_out_x : e.ffn_out_x) + size_t(base)*kHidden);
        if (!ffn && is_engram_layer(layer)) {
            auto st = apply_engram(e, layer == 1 ? 0 : 1, L.engram_wkv, L.engram_wkv_scale,
                                   L.engram_q, L.engram_k, n, s.cur, s.nxt, prefetch, base);
            if (st != HM_ENGINE_OK) return st;
            std::swap(s.cur, s.nxt);
        }
        const uint16_t *result = nullptr;
        auto **direct = split ? nullptr : &result;
        auto launch = [&](OutputReduction *reserved) -> hm_engine_status_t {
            if (!ffn && !e.w.dfly && layer >= 37)
                ops::hc_mean(s.cur, n, e.main_hidden + size_t(base)*kMtpLayers*kHidden,
                             uint32_t(layer - 37)*kHidden, kMtpLayers*kHidden);
            auto &fn = ffn ? L.hc_ffn_fn : L.hc_attn_fn;
            auto *mix = (ffn ? e.hc_ffn24 : e.hc_attn24) + base*24;
            if (!fn.replicated) ops::fill_zero(e.hc_mix, size_t(n)*24*4);
            ops::hc_proj(s.cur, f32_ptr(fn), fn.rows, n, fn.row_off, 24, e.hc_mix, e.hc_partial, e.hc_counters);
            if (!fn.replicated) {
                auto st = allreduce_f32(e, e.hc_mix, n*24);
                if (st != HM_ENGINE_OK) return st;
            }
            if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, f32_ptr(ffn ? L.hc_ffn_scale : L.hc_attn_scale),
                                     f32_ptr(ffn ? L.hc_ffn_base : L.hc_attn_base), mix, n) != HM_OK)
                return HM_ENGINE_E_HIP;
            auto *pre = ffn ? e.hc_attn24 + base*24 : layer ? e.hc_ffn24 + base*24 : e.pre_mix + base*4;
            auto norm = ops::hc_pre_rmsnorm(s.cur, pre, ffn || layer ? 24 : 4,
                                            bf_ptr(ffn ? L.ffn_norm : L.attn_norm), n, e.x_norm);
            if (norm != HM_ENGINE_OK) return norm;
            return ffn ? do_ffn(e,L,n,e.x_norm,base,direct,reserved)
                       : do_attention_layer(e,L,layer,n,e.x_norm,s.runs,base,direct,reserved);
        };
        hm_engine_status_t st;
        if (shape < 0) {
            st = launch(nullptr);
        } else {
            // acquire waits for the previous post reader. No transport call,
            // host wait or Engram I/O is permitted inside the capture.
            OutputReduction reduction;
            st = reduction.begin(e,n*kHidden,ffn);
            if (st != HM_ENGINE_OK) return st;
            const auto &slot = reduction.slot;
            constexpr unsigned stride = std::size(kDecodeRows)*kLayers*2;
            if (slot.slot >= e.graphs.size()/stride || !slot.tx) return HM_ENGINE_E_PROTOCOL;
            auto &graph = e.graphs[slot.slot*stride + (shape*kLayers+layer)*2 + ffn];
            if (!e.warmed[shape]) {
                st = launch(&reduction);
            } else {
                if (!graph.exec) {
                    graph.tx = slot.tx;
                    st = graph.begin(e.stream);
                    if (st != HM_ENGINE_OK) return st;
                    st = graph.end(e.stream,launch(&reduction));
                    if (st != HM_ENGINE_OK) return st;
                }
                if (graph.tx != slot.tx) return HM_ENGINE_E_PROTOCOL;
                st = graph.replay(e.stream);
            }
            if (st != HM_ENGINE_OK) return st;
            const void *src = ffn ? static_cast<const void *>(e.moe_f32) : e.attn_out_x;
            st = reduction.finish(e,src,ffn ? e.ffn_out_x : e.attn_out_x,direct);
        }
        if (st != HM_ENGINE_OK) return st;
        if (!split) {
            post(b, ffn, result);
            if (result != (ffn ? e.ffn_out_x : e.attn_out_x)) return record_consumed(e);
        }
        return HM_ENGINE_OK;
    });
    auto pending = drain_reduction(e);
    if (status != HM_ENGINE_OK) return status;
    if (pending != HM_ENGINE_OK) return pending;
    if (shape >= 0) e.warmed[shape] = true;
    for (uint32_t b = 0; b < schedule.batches; ++b) {
        uint32_t base = schedule.begin(b);
        if (split) post(b, true, e.ffn_out_x + size_t(base)*kHidden);
        auto norm = ops::hc_pre_rmsnorm(state[b].cur, e.hc_ffn24 + base*24, 24, bf_ptr(e.w.norm),
                                        schedule.count(b), e.x_norm + size_t(base)*kHidden);
        if (norm != HM_ENGINE_OK) return norm;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t save_predecessor(Engine &e, SeqState &s, uint32_t first, uint32_t count) {
    auto stream = static_cast<hipStream_t>(e.stream);
    const uint32_t row = first + count - 1;
    for (unsigned stage = 0; stage < 3; ++stage) {
        auto *ring = e.dfly_window + (size_t(s.slot)*3+stage)*kWindow*kKVDim;
        auto scatter = [&](unsigned end, unsigned n) {
            n = std::min<unsigned>(n,kWindow);
            if (!n) return;
            unsigned start = first+end-n;
            ops::ring_scatter_bf16(ring, e.dfly_staged+(stage*kMaxRows+start)*kKVDim,
                                   e.row_pos_dev+start, n);
        };
        unsigned cut = 0;
        if (s.capture != kNoPrefix) {
            cut = s.prefix_end - s.processed;
            if (cut > count) return HM_ENGINE_E_PROTOCOL;
            scatter(cut,cut);
            constexpr size_t bytes = kDflyWindowBytes/3;
            auto *dst = e.prefix_data(s.capture)+kPrefixDflyWindow+stage*bytes;
            if (hipMemcpyAsync(dst,ring,bytes,hipMemcpyDeviceToDevice,stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        scatter(count,count-cut);
    }
    if (e.plan.spec_verify) {
        for (uint32_t i = 0; i < 3; ++i) {
            const auto *picks = e.dfly_topk_save + (i*kSpecCompMaxRows + row)*kIndexTopK;
            if (hipMemcpyAsync(s.dfly_prev_topk + i*kIndexTopK, picks, kIndexTopK*4,
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) return HM_ENGINE_E_HIP;
        }
    }
    if (hipMemcpyAsync(s.dfly_prev_x_norm, e.x_norm + size_t(row)*kHidden, kHidden*2,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) return HM_ENGINE_E_HIP;
    s.dfly_prev_pos = e.plan.rows[row].abs_pos;
    s.dfly_prev_valid = true;
    return HM_ENGINE_OK;
}

hm_engine_status_t forward_execute(Engine &e, const StepPlan &plan, hm_token_cb_t cb,
                                   void *cb_ctx) {
    ops::set_ctx(e.stream, e.device_error);
    if (!e.load_done || !e.fabric_ready) return HM_ENGINE_E_RDMA;
    uint32_t rows = uint32_t(plan.rows.size());
    if (rows > uint32_t(kMaxRows)) return HM_ENGINE_E_CAPACITY;
    const bool multi = plan.spec_verify && plan.slots.size() > 1;
    if (multi && !valid_spec_batch(plan)) return HM_ENGINE_E_PROTOCOL;
    if (plan.spec_verify && !multi) {
        if (plan.slots.size() != 1 || !rows || rows > kSpecMaxRows) return HM_ENGINE_E_PROTOCOL;
        for (uint32_t i = 1; i < rows; ++i)
            if (plan.rows[i].token_id != plan.spec_drafts[i - 1]) return HM_ENGINE_E_PROTOCOL;
    }
    if (&plan != &e.plan) e.plan = plan;
    /* Resolve active sequences and cancel slots in deterministic plan order. */
    for (const auto &sm : plan.slots) {
        e.pending_prefix.erase(sm.seq_id);
        if (sm.kind == 3) {
            SeqState *s = seq_lookup(e, sm.seq_id, false);
            if (s) seq_reset(e, *s);
            continue;
        }
        SeqState *s = seq_lookup(e, sm.seq_id, true);
        if (!s) return HM_ENGINE_E_CAPACITY;
        if (sm.prefix.target || sm.prefix.id != kNoPrefix) {
            auto status = restore_prefix(e, *s, sm);
            if (status != HM_ENGINE_OK) return status;
        }
        s->sp = sm.sp;
        s->has_sample = true;
        if (plan.spec_verify) {
            s->pending_draft_count = 0;
        } else if (!plan.spec_replay) {
            s->pending_draft_count = 0;
            s->pending_q_probs.clear();
            s->pending_q_deterministic = false;
        }
    }
    std::array<int,kMaxRows> row_seqslot;
    Run storage[HM_STEP_MAX_SLOTS];
    unsigned run_count = 0;
    for (uint32_t i = 0; i < rows;) {
        uint32_t slot_index = plan.rows[i].slot_index;
        uint32_t j = i + 1;
        while (j < rows && plan.rows[j].slot_index == slot_index) ++j;
        if (slot_index >= plan.slots.size()) return HM_ENGINE_E_PROTOCOL;
        SeqState *s = seq_lookup(e, plan.slots[slot_index].seq_id, false);
        if (!s) return HM_ENGINE_E_PROTOCOL;
        Run run{slot_index, i, j - i, plan.rows[i].abs_pos, s->slot};
        if (run.p0 != s->processed) return HM_ENGINE_E_PROTOCOL;
        if (uint64_t(run.p0) + run.count > HM_CONTEXT_MAX) return HM_ENGINE_E_CAPACITY;
        for (uint32_t k = i; k < j; ++k) {
            if (plan.rows[k].seq_id != s->seq_id || plan.rows[k].abs_pos != run.p0 + k - i)
                return HM_ENGINE_E_PROTOCOL;
            row_seqslot[k] = s->slot;
        }
        if (run_count >= HM_STEP_MAX_SLOTS) return HM_ENGINE_E_PROTOCOL;
        storage[run_count++] = run;
        i = j;
    }
    std::span runs(storage,run_count);
    /* Snapshot sequence KV state before a speculative verification batch. */
    struct Snapshot {
        std::optional<SpecPages> pages;
        int64_t hist[3];
    } snapshots[HM_STEP_MAX_SLOTS];
    if (plan.spec_verify) {
        auto stream = static_cast<hipStream_t>(e.stream);
        for (const auto &run : runs) {
            if (plan.slots[run.slot_index].kind || run.count == 1) continue;
            auto &snap = snapshots[run.slot_index];
            auto &seq = *e.slot_seq[run.seqslot];
            snap.pages.emplace(seq.pages, run.p0, run.count);
            std::copy_n(seq.eng_hist, 3, snap.hist);
            if (!multi && hipMemcpyAsync(e.spec_snap, e.window_ring + size_t(seq.slot)*kSpecSnapWinBytes,
                                         kSpecSnapWinBytes, hipMemcpyDeviceToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
            if (hipMemcpyAsync(e.spec_snap + kSpecSnapWinBytes + run.slot_index*kSpecSnapCompBytes,
                               e.comp_state + size_t(seq.slot)*3*4*kKVDim, kSpecSnapCompBytes,
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) return HM_ENGINE_E_HIP;
        }
    }
    const auto decodes = unsigned(std::count_if(plan.slots.begin(), plan.slots.end(),
                                               [](auto &sm) { return sm.kind == 0; }));
    const bool mixed = decodes && std::any_of(plan.slots.begin(), plan.slots.end(),
                                              [](auto &sm) { return sm.kind == 1; });
    if (mixed && !plan.spec_verify && rows >= kSpecBatchRows) ++e.mixed_plain_steps;
    bool cache_prefill = false;
    for (const auto &run : runs) {
        if (plan.slots[run.slot_index].kind != 1) continue;
        auto &seq = *e.slot_seq[run.seqslot];
        cache_prefill |= seq.prefix_end != 0;
        for (unsigned i = 0; i < run.count; ++i) {
            seq.history.append(plan.rows[run.row0+i].token_id);
            const uint32_t end = seq.history.end;
            if (end > seq.prefix_end || end%kWindow) continue;
            static_assert(TokenHistory::capacity%kWindow == 0);
            auto *page = seq.history.tokens.data()+(end-kWindow)%TokenHistory::capacity;
            if (!chain_page(seq.prefix.digest, page)) return HM_ENGINE_E_PROTOCOL;
            if (end == seq.prefix_end) seq.capture = reserve_prefix(e, seq);
        }
    }
    if (rows == 0) return HM_ENGINE_OK;
    /* Device row metadata */
    std::array<uint32_t,kMaxRows> pos, tok, erow;
    std::array<uint8_t,kMaxRows> kind, valid;
    for (uint32_t r = 0; r < rows; ++r) {
        if (plan.rows[r].token_id >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
        pos[r] = plan.rows[r].abs_pos;
        tok[r] = plan.rows[r].token_id;
        kind[r] = uint8_t(plan.rows[r].kind);
        erow[r] = plan.rows[r].image_embed_row == UINT32_MAX ? 0 : plan.rows[r].image_embed_row;
        valid[r] = plan.rows[r].kind == 0 ? 1 : 0;
    }
    auto stream = static_cast<hipStream_t>(e.stream);
    if (hipMemcpyAsync(e.row_pos_dev, pos.data(), size_t(rows) * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_token_dev, tok.data(), size_t(rows) * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_kind_dev, kind.data(), rows, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_embed_row_dev, erow.data(), size_t(rows) * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_mask_dev, valid.data(), rows, hipMemcpyHostToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;

    /* Engram n-gram hashes for layers 1 and 14 over the row stream. */
    if (!e.eng_reader[0] || !e.eng_reader[1] || !e.engram_token_map) return HM_ENGINE_E_LOAD;
    auto &eng_prefetch = e.prefetch.next();
    {
        EngCols ec[2];
        if (!engram_local_cols(e, 0, ec[0]) || !engram_local_cols(e, 1, ec[1]))
            return HM_ENGINE_E_LOAD;
        int64_t pad_comp = int64_t(e.engram_token_map[kPadId]);
        for (uint32_t r = 0; r < rows; ++r) {
            SeqState *s = e.slot_seq[row_seqslot[r]];
            int64_t comp = engram_comp_id(tok[r], valid[r] != 0, e.engram_token_map);
            int64_t tokens[4] = {comp, s->eng_hist[0], s->eng_hist[1], s->eng_hist[2]};
            for (int li = 0; li < 2; ++li) {
                uint32_t hr[24];
                engram_hash_row(li, tokens, hr, pad_comp);
                for (int j = 0; j < 8; ++j) {
                    int col = ec[li].col[j];
                    uint64_t off = hm_engram_bucket_offset(uint32_t(li), uint32_t(col));
                    uint64_t rem = hr[col] - off;
                    eng_prefetch.ids[li][size_t(r) * 8 + j] = ec[li].start[j] + rem;
                }
            }
            eng_hist_step(s->eng_hist, comp);
            if (s->capture != kNoPrefix && pos[r]+1 == s->prefix_end)
                std::copy_n(s->eng_hist, 3, e.prefixes[s->capture].eng_hist);
        }
    }
    /* Start async Engram NVMe prefetch for layers 1 and 14 behind embedding + layer 0. */
    e.prefetch.post(rows);
    // Expansion consumes the mapped result before the next slot is acquired.
    hm_engine_status_t st;
    for (uint32_t base = 0; base < rows; base += kAttnBatchRows) {
        const uint32_t n = std::min(rows - base, kAttnBatchRows);
        OutputReduction reduction;
        st = reduction.begin(e, n*kHidden, false);
        if (st != HM_ENGINE_OK) return st;
        auto *local = reduction.dest(e.x_norm);
        ops::fill_zero(local, size_t(n)*kHidden*2);
        ops::embed_gather(e.w.embed, n, e.row_token_dev + base, local, kHidden);
        const uint16_t *result = nullptr;
        st = reduction.finish(e, local, e.x_norm, &result);
        if (st != HM_ENGINE_OK) return st;
        if (plan.n_image_rows) {
            if (result != e.x_norm) {
                if (hipMemcpyAsync(e.x_norm, result, size_t(n)*kHidden*2,
                                   hipMemcpyDeviceToDevice, stream) != hipSuccess) return HM_ENGINE_E_HIP;
                st = record_consumed(e);
                if (st != HM_ENGINE_OK) return st;
                result = e.x_norm;
            }
            ops::image_merge(e.x_norm, e.row_kind_dev + base, e.row_embed_row_dev + base, n,
                             e.w.image_start_full, e.w.image_end_full, e.w.image_newline_full, e.img_embed);
        }
        ops::expand_hc(result, e.h_bf16 + size_t(base)*kHcDim, n);
        if (result != e.x_norm) {
            st = record_consumed(e);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    st = target_layers(e, rows, runs, eng_prefetch);
    if (st != HM_ENGINE_OK) return st;
    if (e.w.dfly) {
        for (const auto &run : runs) {
            if (plan.spec_verify && !plan.slots[run.slot_index].kind) continue;
            st = save_predecessor(e, *e.slot_seq[run.seqslot], run.row0, run.count);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    st = check_device_error(e);
    if (st != HM_ENGINE_OK) return st;
    bool spec_any = false;
    for (const auto &sm : plan.slots)
        if (sm.kind != 3 && (sm.sp.flags & 1u)) spec_any = true;
    if (!plan.spec_verify && (spec_any || cache_prefill) && rows > 0) {
        st = mtp_seed(e, rows, row_seqslot);
        if (st != HM_ENGINE_OK) return st;
    }
    if (plan.spec_verify && !e.w.dfly && (spec_any || cache_prefill)) {
        for (const auto &run : runs) {
            if (plan.slots[run.slot_index].kind != 1) continue;
            st = mtp_seed(e, run.count, row_seqslot, run.row0);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    if (cache_prefill) {
        for (const auto &run : runs) {
            auto &seq = *e.slot_seq[run.seqslot];
            if (seq.capture != kNoPrefix) {
                st = capture_prefix(e, seq, run.row0 + seq.prefix_end-run.p0-1);
                if (st != HM_ENGINE_OK) return st;
            }
            if (run.p0+run.count >= seq.prefix_end) seq.prefix_end = 0;
        }
    }
    hm_engine_status_t cb_status = HM_ENGINE_OK;
    DraftRequest requests[kSpecSlots];
    unsigned pending = 0;
    auto finish = [&]() {
        auto status = propose_batch(e, {requests,pending}, decodes, plan.step_id);
        if (status != HM_ENGINE_OK) return status;
        status = check_device_error(e);
        return status != HM_ENGINE_OK ? status : cb_status;
    };
    HeadRows head;
    if (!head.build(plan)) return HM_ENGINE_E_PROTOCOL;
    uint32_t picks[kSpecMaxRows];
    if (head.size) {
        const auto *input = e.x_norm;
        if (head.size == 1) input += size_t(head.source[0])*kHidden;
        else if (head.size != rows) {
            std::copy_n(head.source,head.size,e.arg_host_buf);
            if (hipMemcpyAsync(e.group_start_dev,e.arg_host_buf,head.size*sizeof(unsigned),
                               hipMemcpyHostToDevice,stream) != hipSuccess) return HM_ENGINE_E_HIP;
            ops::gather_rows_bf16(e.x_norm,kHidden,e.group_start_dev,head.size,e.tmp_bf16);
            input = e.tmp_bf16;
        }
        st = linear_bf16_to_f32(e,input,e.w.head,head.size,e.index_logits);
        if (st != HM_ENGINE_OK) return st;
        if (head.greedy) {
            ops::logits_local_argmax(e.index_logits,head.size,e.w.head_rows,e.w.head_off,
                                     e.tmp_u32,reinterpret_cast<float *>(e.tmp_u32+head.size));
            st = readback_args(e,head.size);
            if (st != HM_ENGINE_OK) return st;
            if (multi || !plan.spec_verify) {
                float scores[kSpecMaxRows];
                std::memcpy(scores,e.arg_host_buf+head.size,head.size*sizeof(float));
                st = inline_pick_batch(e,scores,e.arg_host_buf,head.size,picks);
                if (st != HM_ENGINE_OK) return st;
            }
        }
    }
    if (plan.spec_verify) {
        if (!multi && head.size != rows) return HM_ENGINE_E_PROTOCOL;
        for (const auto &run : runs) {
            auto &snap = snapshots[run.slot_index];
            auto *s = e.slot_seq[run.seqslot];
            const bool prefill = plan.slots[run.slot_index].kind == 1;
            const auto count = run.count;
            if (prefill && !(plan.slots[run.slot_index].flags & 1u)) {
                s->processed += count;
                continue;
            }
            const auto *drafts = plan.spec_drafts + run.row0;
            const SampleParams &sp = s->sp;
            auto &emitted_tokens = e.emitted_buf;
            emitted_tokens.clear();
            SpecVerifyMode vmode = spec_verify_mode(
                sp, s->pending_q_deterministic, s->pending_q_probs.size(), prefill ? 1 : count);
            if (vmode == SpecVerifyMode::Missing) return HM_ENGINE_E_PROTOCOL;
            bool greedy = vmode == SpecVerifyMode::Greedy;
            uint32_t remaining = UINT32_MAX;
            if (sp.max_tokens != 0) {
                if (s->emitted >= sp.max_tokens) return HM_ENGINE_E_PROTOCOL;
                remaining = sp.max_tokens - s->emitted;
            }
            unsigned first = head.offset[run.slot_index];
            if (prefill) {
                uint32_t token = 0;
                if (greedy) token = picks[first];
                else {
                    auto *logits = e.index_logits + size_t(first)*e.w.head_rows;
                    st = sample_row(e,logits,e.w.head_rows,e.w.head_off,sp,plan.step_id,
                                    s->seq_id,s->emitted,&token);
                    if (st != HM_ENGINE_OK) return st;
                }
                emitted_tokens.push_back(token);
            } else if (greedy && multi) {
                const auto *target = picks + first;
                unsigned accepted = greedy_commit_count(target, drafts, count, remaining, sp.eos_token_id);
                emitted_tokens.assign(target, target+accepted);
            } else if (greedy) {
                st = greedy_verify_picks(e, plan, remaining, sp.eos_token_id);
                if (st != HM_ENGINE_OK) return st;
            } else {
                auto &p_raw = e.p_raw_buf;
                auto &p_probs = e.p_probs_buf;
                auto &residual = e.residual_buf;
                for (uint32_t r = 0; r < count; ++r) {
                    if (emitted_tokens.size() >= remaining) break;
                    st = gather_full_logits(e, e.index_logits + size_t(first+r) * e.w.head_rows,
                                            e.w.head_rows, e.w.head_off, p_raw.data());
                    if (st != HM_ENGINE_OK) return st;
                    build_distribution(p_raw.data(), kVocab, sp.temperature, sp.top_k, sp.top_p,
                                       p_probs);
                    Rng vrng(mix64(sp.seed ^ (plan.step_id * 0x9e3779b97f4a7c15ULL) ^
                                   (uint64_t(s->seq_id) << 32) ^ uint64_t(s->emitted + r) ^
                                   0xD1B54A32D192ED03ULL));
                    if (r + 1 < count) {
                        uint32_t d = drafts[r];
                        const double *qp = &s->pending_q_probs[size_t(r) * kVocab];
                        double qd = qp[d];
                        double u = vrng.uniform01();
                        if (qd > 0.0 && u * qd < p_probs[d]) {
                            emitted_tokens.push_back(d);
                            if (sp.eos_token_id != 0 && d == sp.eos_token_id) break;
                            continue;
                        }
                        double z = 0.0;
                        for (int t = 0; t < kVocab; ++t) {
                            double qv = qp[t];
                            double rv = p_probs[t] > qv ? p_probs[t] - qv : 0.0;
                            residual[t] = rv;
                            z += rv;
                        }
                        uint32_t y = (z > 0.0) ? sample_distribution(residual, vrng)
                                               : sample_distribution(p_probs, vrng);
                        emitted_tokens.push_back(y);
                        break;
                    }
                    /* Row V - 1 samples a pure target bonus token (no proposal). */
                    emitted_tokens.push_back(sample_distribution(p_probs, vrng));
                }
            }
            uint32_t valid_rows = prefill ? count : spec_valid_rows(count, uint32_t(emitted_tokens.size()));
            auto stream0 = static_cast<hipStream_t>(e.stream);
            if (valid_rows < count) {
                const uint32_t p0 = run.p0;
                /* Transactional rollback: restore only state past valid_rows. */
                ops::window_restore_span(e.window_ring + size_t(s->slot) * kSpecSnapWinBytes,
                                         e.spec_snap, p0, valid_rows, count - valid_rows,
                                         multi ? run.row0 : UINT32_MAX);
                if (hipMemcpyAsync(e.comp_state + size_t(s->slot) * 3 * 4 * kKVDim,
                                   e.spec_snap + kSpecSnapWinBytes + run.slot_index*kSpecSnapCompBytes,
                                   kSpecSnapCompBytes,
                                   hipMemcpyDeviceToDevice, stream0) != hipSuccess)
                    return HM_ENGINE_E_HIP;
                for (uint32_t cidx = 0; cidx < 3; ++cidx) {
                    float *state = e.comp_state + ((size_t(s->slot) * 3 + cidx) * 4 * kKVDim);
                    ops::compression_step(spec_comp_save_kv(e.spec_snap, cidx) + size_t(run.row0)*kKVDim,
                                          spec_comp_save_gate(e.spec_snap, cidx) + size_t(run.row0)*kKVDim,
                                          valid_rows, p0, state, state + 2 * kKVDim, e.comp_kv_pairs,
                                          e.comp_gate_pairs);
                }
                if (snap.pages->rollback(s->pages, e, valid_rows))
                    ops::store_u32(e.page_table_dev + size_t(s->slot) * kPageTableStride +
                                   snap.pages->last, UINT32_MAX);
                if (e.eng_reader[0] && e.eng_reader[1] && e.engram_token_map)
                    eng_hist_rollback(s->eng_hist, snap.hist, tok.data()+run.row0, valid.data()+run.row0,
                                      valid_rows, e.engram_token_map);
                else
                    std::memcpy(s->eng_hist, snap.hist, sizeof(snap.hist));
            }
            if (!prefill && e.w.dfly) {
                st = save_predecessor(e, *s, run.row0, valid_rows);
                if (st != HM_ENGINE_OK) return st;
            } else if (!multi && spec_any) {
                st = mtp_seed(e, valid_rows, row_seqslot, run.row0);
                if (st != HM_ENGINE_OK) return st;
            }
            if (!prefill) s->observe(count,valid_rows);
            s->processed += valid_rows;
            for (uint32_t tok_id : emitted_tokens) {
                uint32_t flags = prefill ? 8u : 0u;
                if (s->emitted == 0) flags |= 1u;
                bool is_eos = (sp.eos_token_id != 0 && tok_id == sp.eos_token_id);
                if (is_eos) flags |= 2u;
                if (e.cfg.rank == 0 && cb && cb_status == HM_ENGINE_OK) {
                    std::string text;
                    if (!is_eos) tokenizer_text(e, *s, tok_id, &text);
                    hm_token_event_t ev{};
                    ev.seq_id = s->seq_id;
                    ev.token_id = tok_id;
                    ev.index = s->emitted;
                    ev.flags = flags;
                    ev.step_id = plan.step_id;
                    ev.text = text.empty() ? nullptr : reinterpret_cast<const uint8_t *>(text.data());
                    ev.text_len = uint32_t(text.size());
                    if (cb(cb_ctx, &ev) != 0) cb_status = HM_ENGINE_E_PROTOCOL;
                }
                s->emitted++;
                s->history.append(tok_id);
                if (is_eos) {
                    s->finished = true;
                    break;
                }
            }
            s->pending_draft_count = 0;
            s->pending_q_probs.clear();
            s->pending_q_deterministic = false;
            if (!prefill) {
                if (pending >= kSpecSlots || emitted_tokens.empty()) return HM_ENGINE_E_PROTOCOL;
                requests[pending++] = {s,emitted_tokens.back()};
            }
        }
        if (multi && !e.w.dfly && spec_any) {
            st = mtp_seed(e,rows,row_seqslot,0,true);
            if (st != HM_ENGINE_OK) return st;
        }
        // Drafting reuses x_norm and logits. Consume every target row first.
        return finish();
    }
    const bool batch_draft = decodes <= kSpecSlots &&
        std::all_of(plan.slots.begin(), plan.slots.end(), [](const SlotMeta &sm) {
            return sm.kind == 1 || sm.kind == 3 ||
                   (!sm.kind && sm.token_count == 1 && (sm.sp.flags & 1u));
        });
    for (uint32_t r = 0; r < rows; ++r) {
        if (!(plan.rows[r].flags & 2u)) continue;
        SeqState *s = e.slot_seq[row_seqslot[r]];
        if (!s) return HM_ENGINE_E_PROTOCOL;
        const SampleParams &sp = s->sp;
        unsigned index = head.offset[plan.rows[r].slot_index];
        uint32_t token = 0;
        if (spec_greedy(sp)) token = picks[index];
        else {
            auto *logits = e.index_logits + size_t(index)*e.w.head_rows;
            st = sample_row(e,logits,e.w.head_rows,e.w.head_off,sp,plan.step_id,
                            s->seq_id,s->emitted,&token);
            if (st != HM_ENGINE_OK) return st;
        }
        uint32_t flags = 0;
        if (s->emitted == 0) flags |= 1u;
        bool is_eos = (sp.eos_token_id != 0 && token == sp.eos_token_id);
        if (is_eos) flags |= 2u;
        if (plan.rows[r].slot_index < plan.slots.size() &&
            plan.slots[plan.rows[r].slot_index].kind == 1)
            flags |= 8u;
        // The batched greedy readback already checked the stream error word
        // before any callback. Only sampled rows may have queued more work.
        if (!spec_greedy(sp)) {
            st = check_device_error(e);
            if (st != HM_ENGINE_OK) return st;
        }
        if (e.cfg.rank == 0 && cb && cb_status == HM_ENGINE_OK) {
            std::string text;
            if (!is_eos) tokenizer_text(e, *s, token, &text);
            hm_token_event_t ev{};
            ev.seq_id = s->seq_id;
            ev.token_id = token;
            ev.index = s->emitted;
            ev.flags = flags;
            ev.step_id = plan.step_id;
            ev.text = text.empty() ? nullptr : reinterpret_cast<const uint8_t *>(text.data());
            ev.text_len = uint32_t(text.size());
            if (cb(cb_ctx, &ev) != 0) cb_status = HM_ENGINE_E_PROTOCOL;
        }
        s->emitted++;
        s->history.append(token);
        if (is_eos) s->finished = true;
        const auto &meta = plan.slots[plan.rows[r].slot_index];
        if (!plan.spec_replay && batch_draft &&
            (meta.kind == 0 || (meta.kind == 1 && plan.slots.size() == 1))) {
            if (pending >= kSpecSlots) return HM_ENGINE_E_PROTOCOL;
            requests[pending++] = {s,token};
        }
    }
    for (const auto &run : runs) e.slot_seq[run.seqslot]->processed += run.count;
    return finish();
}

} // namespace hmrt
