#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "engram_allgather.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <vector>

namespace hmrt {

static inline hm_context ctx_of(Engine &e) {
    return hm_context{static_cast<void *>(e.stream), e.device_error};
}
static inline uint16_t *bf_ptr(const TensorRef &t) { return const_cast<uint16_t *>(reinterpret_cast<const uint16_t *>(t.ptr)); }
static inline float *f32_ptr(const TensorRef &t) { return const_cast<float *>(reinterpret_cast<const float *>(t.ptr)); }
static inline void note_graph_replay_profile(Engine &e, const DecodeGraph &graph) noexcept {
    if (auto *p = step_prof(e)) p->note_graph_replay(graph.profile);
}

// Only a clipped short span needs padding. The grouped expert arena is
// idle during projections. Neither the collective nor the cache sees padding.
template<class T, class Compute>
static hm_engine_status_t padded_projection(Engine &e, const uint16_t *x, T *out,
        unsigned live, unsigned launch, unsigned k, unsigned n, Compute compute) {
    const size_t stride = size_t(k)*sizeof(*x);
    const size_t input = (launch*stride+255)&~size_t(255);
    if (!e.moe_grouped_scratch || launch < live || launch > 65 ||
        input+size_t(launch)*n*sizeof(T) > e.grouped_bytes()) return HM_ENGINE_E_CAPACITY;
    auto *base = static_cast<uint8_t *>(e.moe_grouped_scratch);
    auto *y = reinterpret_cast<T *>(base+input);
    auto stream = static_cast<hipStream_t>(e.stream);
    if (hipMemcpyAsync(base,x,live*stride,hipMemcpyDeviceToDevice,stream) != hipSuccess ||
        hipMemsetAsync(base+live*stride,0,(launch-live)*stride,stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    auto st = compute(reinterpret_cast<const uint16_t *>(base),launch,y);
    if (st != HM_ENGINE_OK) return st;
    return hipMemcpyAsync(out,y,size_t(live)*n*sizeof(T),hipMemcpyDeviceToDevice,stream) == hipSuccess
        ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

hm_engine_status_t linear_bf16_to_bf16(Engine &e, const uint16_t *x, const TensorRef &w,
                                       const TensorRef *scale, uint32_t rows, uint16_t *out,
                                       unsigned original) {
    if (!rows) return HM_ENGINE_OK;
    unsigned launch = ProjectionSlice{original}.launch(rows,w.dtype == DType::F8);
    if (launch != rows) return padded_projection(e,x,out,rows,launch,w.cols,w.rows,
        [&](auto *src, unsigned m, auto *dst) { return linear_bf16_to_bf16(e,src,w,scale,m,dst); });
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
                                      uint32_t rows, float *out, unsigned original) {
    if (!rows) return HM_ENGINE_OK;
    unsigned launch = ProjectionSlice{original}.launch(rows,false);
    if (launch != rows) return padded_projection(e,x,out,rows,launch,w.cols,w.rows,
        [&](auto *src, unsigned m, auto *dst) { return linear_bf16_to_f32(e,src,w,m,dst); });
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

hm_engine_status_t linear_bf16_to_f32_cached(Engine &e, const uint16_t *x, const TensorRef &w,
                                             uint32_t rows, float *out) {
    if (!rows) return HM_ENGINE_OK;
    hm_context ctx = ctx_of(e);
    uint32_t n = w.rows, k = w.cols;
    if (w.is_zip3) {
        auto status = hm_zip3_gemm_cached(ctx, x, w.zip3, out, rows, n, k);
        return status == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    auto status = hm_bf16_gemm_cached(ctx, x, reinterpret_cast<const hm_bf16 *>(w.ptr), out, rows,
                                      n, k);
    return status == HM_OK ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}


hm_engine_status_t project_hc(Engine &e, const uint16_t *cur, const TensorRef &fn, unsigned rows,
                              unsigned original) {
    if (fn.rows != (fn.replicated ? 24u : 8u)) return HM_ENGINE_E_LOAD;
    auto *out = fn.replicated ? e.hc_mix : e.coll_f32;
    ops::hc_proj(cur,f32_ptr(fn),fn.rows,rows,0,fn.rows,out,e.hc_partial,e.hc_counters,original);
    if (fn.replicated) return HM_ENGINE_OK;
    return allgather_columns(e,out,rows,fn.rows,fn.row_off,24,e.hc_mix,ShardSplit::Rows);
}

static hm_engine_status_t gather_topk(Engine &e, const TensorRef &w, const TensorRef *scale,
                                      const uint16_t *x, uint32_t rows, uint16_t *out_full,
                                      uint32_t full_rows, ShardSplit split, unsigned original) {
    // Row-split or replicated linear output collected on every rank.
    if (w.replicated) return linear_bf16_to_bf16(e, x, w, scale, rows, out_full, original);
    if (w.cols == 0) return HM_ENGINE_E_LOAD;
    uint16_t *local = e.tmp_bf16;
    hm_engine_status_t st = linear_bf16_to_bf16(e, x, w, scale, rows, local, original);
    if (st != HM_ENGINE_OK) return st;
    return allgather_columns(e,local,rows,w.rows,w.row_off,full_rows,out_full,split);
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
                              const uint16_t *x_bf16, uint16_t *y_bf16, bool preserve_rows,
                              ProjectionSlice slice) {
    if (!rows) return HM_ENGINE_OK;
    hm_context ctx = ctx_of(e);
    const uint32_t ng = uint32_t(L.n_groups);
    if (!slice.original) slice.original = rows;
    if (L.wo_a_fp8) {
        unsigned launch = slice.launch(rows,true);
        if (launch != rows)
            return padded_projection(e,x_bf16,y_bf16,rows,launch,ng*kGroupRows,ng*kOLora,
                [&](auto *src, unsigned m, auto *dst) { return apply_wo_a(e,L,m,src,dst); });
        hm_weights ww{L.wo_a.ptr, L.wo_a_scale.ptr};
        return hm_fp8_ue8m0_grouped_gemm_bf16(ctx, x_bf16, ww, y_bf16, rows, ng,
                                               kOLora, kGroupRows) == HM_OK
                   ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    const uint32_t chunk = std::min<uint32_t>(rows, kApplyWoAChunkRows);
    uint16_t *gx = e.tmp_bf16;
    uint16_t *gy = e.tmp_bf16 + size_t(chunk) * 4096;
    for (uint32_t r0 = 0; r0 < rows;) {
        const auto tile = slice.tile(r0,kApplyWoAChunkRows);
        uint32_t cnt = std::min(tile.original-tile.offset,rows-r0);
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
            auto st = preserve_rows && cnt > 16 ? ops::dense_rows(group,gx,cnt,gy,HM_BF16) :
                                                  linear_bf16_to_bf16(e,gx,group,nullptr,cnt,gy,tile.original);
            if (st != HM_ENGINE_OK) return st;
            ops::scatter_group_cols_bf16(gy, cnt, 1024, g * 1024, ng * 1024,
                                         y_bf16 + size_t(r0) * ng * 1024);
        }
        r0 += cnt;
    }
    return HM_ENGINE_OK;
}

bool EngramPrefetch::Job::wait(unsigned layer, unsigned end) {
    for (;;) {
        int n = ready[layer].load(std::memory_order_acquire);
        if (n < 0) return false;
        if (unsigned(n) >= end) return true;
        ready[layer].wait(n,std::memory_order_acquire);
    }
}

hm_engine_status_t EngramPrefetch::start(Engine &e, Gather gather, std::span<uint8_t> test_landing) {
    if (worker.joinable() || !gather) return HM_ENGINE_E_PROTOCOL;
    uint8_t *host = test_landing.data(), *dev = nullptr;
    if (test_landing.empty()) {
        if (hipHostMalloc(&landing,kEngramLandingBytes,hipHostMallocMapped | hipHostMallocCoherent)
            != hipSuccess) return HM_ENGINE_E_HIP;
        host = landing;
        if (hipHostGetDevicePointer(reinterpret_cast<void **>(&dev),host,0) != hipSuccess) {
            stop();
            return HM_ENGINE_E_HIP;
        }
    } else if (test_landing.size() < kEngramLandingBytes || gather == hm_engram_gather_8col_progressive_flat)
        return HM_ENGINE_E_INVALID;
    for (auto &job : jobs) {
        for (unsigned i = 0; i < 2; ++i) {
            job.ids[i].resize(size_t(kMaxRows)*8);
            job.payloads[i] = {host,kEngramLayerBytes};
            job.mapped[i] = dev;
            host += kEngramLayerBytes;
            if (dev) dev += kEngramLayerBytes;
        }
    }
    cancel = 0;
    stop_requested.store(false, std::memory_order_release);
    exited.store(false, std::memory_order_release);
    cleanup_state.store(kMainOwns, std::memory_order_release);
    scrub_landing_on_exit.store(false, std::memory_order_release);
    worker = std::thread([this,&e,gather] {
        struct ExitGuard {
            EngramPrefetch &self;
            ~ExitGuard() {
                self.request.store(0, std::memory_order_seq_cst);
                self.request.notify_all();
                uint8_t expected = kMainOwns;
                if (!self.cleanup_state.compare_exchange_strong(
                        expected, kWorkerExited, std::memory_order_acq_rel)) {
                    self.scrub_job_ids(self.current.load(std::memory_order_acquire), false);
                    if (self.scrub_landing_on_exit.load(std::memory_order_acquire))
                        self.scrub_payloads_in_place();
                }
                {
                    std::lock_guard<std::mutex> lk(self.exit_mu);
                    self.exited.store(true, std::memory_order_release);
                }
                self.exit_cv.notify_all();
            }
        } exit_guard{*this};
        auto update_ready = [](std::atomic<int> &ready, int val) {
            int cur = ready.load(std::memory_order_acquire);
            while (cur >= 0) {
                if (ready.compare_exchange_weak(cur, val, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
                    ready.notify_all();
                    return;
                }
            }
        };
        for (;;) {
            request.wait(0, std::memory_order_acquire);
            const auto rows = request.load(std::memory_order_acquire);
            if (rows == UINT32_MAX || stop_requested.load(std::memory_order_acquire)) return;
            if (rows == 0) continue;
            auto &job = jobs[current.load(std::memory_order_acquire) & 1u];
            bool ok = true;
            for (unsigned li = 0; li < 2; ++li) {
                struct Progress {
                    std::atomic<int> &ready;
                    unsigned total;
                    const uint32_t *cancel_flag;
                } progress{job.ready[li], rows, &cancel};
                auto publish = [](unsigned n, void *ptr) {
                    auto &p = *static_cast<Progress *>(ptr);
                    if (__atomic_load_n(p.cancel_flag, __ATOMIC_ACQUIRE) != 0) return 1;
                    // Do not expose the last chunk until the transport reports success.
                    if (n < p.total) {
                        int cur = p.ready.load(std::memory_order_acquire);
                        while (cur >= 0) {
                            if (p.ready.compare_exchange_weak(cur, int(n),
                                                              std::memory_order_acq_rel,
                                                              std::memory_order_acquire)) {
                                p.ready.notify_all();
                                break;
                            }
                        }
                    }
                    return 0;
                };
                uint32_t ready_rows = 0;
                ok = ok && !__atomic_load_n(&cancel, __ATOMIC_ACQUIRE) &&
                     gather(e.eng_reader[li],e.eng_tier0[li],e.eng_tier1[li],
                            job.ids[li].data(),rows,kEngramChunkRows,job.payloads[li].data(),
                            0,&ready_rows,publish,&progress,&cancel) == HM_TRANSPORT_OK &&
                     __atomic_load_n(&ready_rows,__ATOMIC_ACQUIRE) == rows &&
                     !__atomic_load_n(&cancel, __ATOMIC_ACQUIRE);
                update_ready(job.ready[li], ok ? int(rows) : -1);
            }
            request.store(0, std::memory_order_seq_cst);
            request.notify_all();
            if (stop_requested.load(std::memory_order_seq_cst)) return;
        }
    });
    return HM_ENGINE_OK;
}

EngramPrefetch::Job &EngramPrefetch::next() {
    if (auto rows = request.load()) request.wait(rows);
    const uint32_t next_slot = current.load(std::memory_order_relaxed) ^ 1u;
    current.store(next_slot, std::memory_order_release);
    auto &job = jobs[next_slot];
    for (auto &status : job.ready) status.store(0);
    return job;
}

void EngramPrefetch::post(uint32_t rows) {
    request.store(rows);
    request.notify_all();
}

void EngramPrefetch::stop() {
    if (worker.joinable()) {
        if (!stop_bounded(std::chrono::steady_clock::now() + std::chrono::seconds(2), true) &&
            worker.joinable()) {
            worker.join();
            request.store(0, std::memory_order_release);
        }
    }
    scrub_payloads_in_place();
    if (landing) {
        report_cleanup(hipHostFree(landing));
        landing = nullptr;
    }
    for (auto &job : jobs) {
        for (auto &ids : job.ids) scrub_host_vec(ids, false);
        for (auto &payload : job.payloads) payload = {};
        for (auto &mapped : job.mapped) mapped = nullptr;
    }
}

hm_engine_status_t apply_engram(Engine &e, int layer_idx, const TensorRef &wkv,
                                const TensorRef &wkv_scale, const TensorRef &qw,
                                const TensorRef &kw, uint32_t rows,
                                const uint16_t *x_in, uint16_t *y_out,
                                EngramPrefetch::Job &prefetch, uint32_t base) {
    if (!e.eng_reader[layer_idx]) return HM_ENGINE_E_LOAD;
    if (!prefetch.mapped[layer_idx] || uint64_t(base)+rows > kMaxRows) return HM_ENGINE_E_INVALID;
    const auto *all_payloads = prefetch.mapped[layer_idx]+size_t(base)*8*HM_ENGRAM_ROW_SLOT_BYTES;
    const uint32_t chunk = kEngramChunkRows;
    const auto &root = e.owner ? *e.owner : e;
    const bool ag_ready = root.engram_allgather_embed &&
                          root.cfg.world_size == HM_RDMA_WORLD_SIZE &&
                          root.cfg.rank < HM_RDMA_WORLD_SIZE &&
                          e.gather_buf && e.eng_embed_all && e.eng_partial_f32 &&
                          root.eng_wkv_peer_w[layer_idx][0] &&
                          root.eng_wkv_peer_w[layer_idx][1] &&
                          root.eng_wkv_peer_s[layer_idx][0] &&
                          root.eng_wkv_peer_s[layer_idx][1];
    if (root.engram_allgather_embed && !e.cp_capture() && !ag_ready) return HM_ENGINE_E_LOAD;
    const bool overlap = rows > chunk && e.pingpong && !e.pipe;
    const auto source = prompt_shape(e,base,rows,{rows});
    unsigned previous = 0;
    auto gate = [&](unsigned first, unsigned count) {
        ops::engram_gate(x_in + size_t(first)*kHcDim, e.eng_kv_bf16, bf_ptr(qw), bf_ptr(kw),
                         e.row_mask_dev+base+first, count, y_out + size_t(first)*kHcDim);
    };
    for (uint32_t r0 = 0, cnt; r0 < rows; r0 += cnt) {
        const auto tile = source.tile(r0,chunk);
        cnt = std::min(tile.original-tile.offset,rows-r0);
        const bool use_ag = engram_ag::eligible(
            ag_ready, root.engram_allgather_min_rows, root.cfg.world_size,
            root.cfg.rank, cnt, chunk, e.cp_capture());
        if (use_ag) {
            if (previous) {
                auto status = drain_reduction(e);
                if (status != HM_ENGINE_OK) return status;
                gate(r0-previous,previous);
                previous = 0;
            }
            if (!prefetch.wait(layer_idx,base+r0+cnt)) return HM_ENGINE_E_LOAD;
            ops::dequant_engram_rows(all_payloads+size_t(r0)*8*HM_ENGRAM_ROW_SLOT_BYTES,
                                     e.eng_embed,cnt);
            auto status = allgather_engram_embed(e,e.eng_embed,cnt,e.eng_embed_all);
            if (status != HM_ENGINE_OK) return status;
            const unsigned me = root.cfg.rank;
            hm_weights rank_w[HM_RDMA_WORLD_SIZE]{};
            for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
                if (r == me) {
                    rank_w[r] = {wkv.ptr, wkv_scale.ptr};
                } else {
                    const unsigned slot = engram_ag::peer_slot(me, r);
                    if (slot >= 2u) return HM_ENGINE_E_INVALID;
                    rank_w[r] = {root.eng_wkv_peer_w[layer_idx][slot],
                                 root.eng_wkv_peer_s[layer_idx][slot]};
                }
            }
            hm_context ctx = ctx_of(e);
            const size_t slice_elems = size_t(cnt) * engram_ag::kEmbedDim;
            const uint32_t out_elems = cnt * engram_ag::kKvDim;
            const unsigned launch = tile.launch(cnt,true);
            auto run_rank_gemm = [&](unsigned r, float *dst) -> hm_engine_status_t {
                const uint16_t *xr = e.eng_embed_all + size_t(r) * slice_elems;
                auto project = [&](const uint16_t *x, unsigned n, float *out) {
                    return hm_fp8_ue8m0_gemm_wmma_bf16(ctx,x,rank_w[r],out,HM_FP32,n,
                                                       engram_ag::kKvDim,engram_ag::kEmbedDim) == HM_OK
                        ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
                };
                return launch == cnt
                    ? project(xr,cnt,dst)
                    : padded_projection(e,xr,dst,cnt,launch,engram_ag::kEmbedDim,
                                        engram_ag::kKvDim,project);
            };
            status = run_rank_gemm(0u, e.tmp_f32);
            if (status != HM_ENGINE_OK) return status;
            status = run_rank_gemm(1u, e.eng_partial_f32);
            if (status != HM_ENGINE_OK) return status;
            ops::engram_accum_f32(e.tmp_f32, e.eng_partial_f32, out_elems);
            status = run_rank_gemm(2u, e.eng_partial_f32);
            if (status != HM_ENGINE_OK) return status;
            ops::engram_sum_to_bf16(e.tmp_f32, e.eng_partial_f32, e.eng_kv_bf16, out_elems);
            gate(r0,cnt);
            continue;
        }
        if (e.cp_capture()) {
            const uint64_t *guard = nullptr;
            auto status = e.cp->wait_engram(e,layer_idx,&guard);
            if (status != HM_ENGINE_OK) return status;
            ops::dequant_engram_rows(nullptr,e.eng_embed,cnt,e.decode,layer_idx,guard);
        } else {
            if (!prefetch.wait(layer_idx,base+r0+cnt)) return HM_ENGINE_E_LOAD;
            ops::dequant_engram_rows(all_payloads+size_t(r0)*8*HM_ENGRAM_ROW_SLOT_BYTES,e.eng_embed,cnt);
        }
        hm_context ctx = ctx_of(e);
        hm_weights ww{wkv.ptr, wkv_scale.ptr};
        auto project = [&](const uint16_t *x, unsigned n, float *out) {
            return hm_fp8_ue8m0_gemm_wmma_bf16(ctx,x,ww,out,HM_FP32,n,25600,2048) == HM_OK
                ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
        };
        unsigned launch = tile.launch(cnt,true);
        auto st = launch == cnt ? project(e.eng_embed,cnt,e.tmp_f32) :
            padded_projection(e,e.eng_embed,e.tmp_f32,cnt,launch,2048,25600,project);
        if (st != HM_ENGINE_OK) return st;
        if (!overlap) {
            auto status = e.cp_capture() ? e.cp->reduce(e,e.tmp_f32,e.eng_kv_bf16,cnt*25600,true)
                                         : allreduce_f32_to_bf16(e,e.tmp_f32,e.eng_kv_bf16,cnt*25600);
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
        // A prefix hit can leave less than a full chunk in the first tile.
        if (previous) gate(r0-previous,previous);
        previous = cnt;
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

Rng filtered_rng(uint64_t seed, uint64_t step, uint32_t sequence, uint32_t position) {
    // Keep step bits out of the position counter (e.g. step 2/position 0 vs 3/2).
    return Rng(mix64(mix64(seed ^ step) ^ (uint64_t(sequence) << 32) ^ position));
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
        dec_cap::PickTrace *tr = e.spec_telemetry.synthetic_decisions_enabled() &&
                                         off + n <= e.dec_picks.size()
                                     ? e.dec_picks.data() + off : nullptr;
        auto st = inline_pick_batch(e, scores, e.arg_host_buf + off, n, out.data() + off, tr);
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
    // Top-k and top-p use the entire unrounded vocabulary distribution.
    auto &full = e.p_raw_buf;
    hm_engine_status_t st = gather_full_logits(e, local_logits, n_local, col_off, full.data());
    if (st != HM_ENGINE_OK) return st;
    auto rng = filtered_rng(sp.seed,step_id,seq_id,emit_index);
    uint32_t tok = sample_logits(full.data(), kVocab, sp.temperature, sp.top_k, sp.top_p, rng);
    st = agree_token(e,tok);
    if (st != HM_ENGINE_OK) return st;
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
            if (phys == UINT32_MAX)
                return e.fabric_fatal ? HM_ENGINE_E_HIP : HM_ENGINE_E_CAPACITY;
            seq.pages[logical] = phys;
            ops::store_u32(
                e.page_table_dev + size_t(seq.slot) * kPageTableStride + logical, phys);
        }
    }
    return HM_ENGINE_OK;
}

// A large run must keep the native WMMA order. Adjacent short runs share
// one grid, retaining the four GEMV accumulation chains for every row.
template<class T>
static hm_engine_status_t project_runs(Engine &e, const TensorRef &w, const uint16_t *x,
        T *out, std::span<const Run> runs, unsigned ratio) {
    unsigned first = 0, pending = 0;
    unsigned original = 0;
    const auto &plan = (e.owner ? e.owner : &e)->plan;
    if (runs.size() == 1 && runs.front().slot_index < plan.slots.size()) {
        const auto &run = runs.front();
        original = prompt_slice(plan.slots[run.slot_index],run.p0).original/ratio;
    }
    auto project = [&](unsigned n, bool independent) {
        const auto *src = x+size_t(first)*w.cols;
        auto *dst = out+size_t(first)*w.rows;
        first += n;
        if (independent && n > 16)
            return ops::dense_rows(w,src,n,dst,sizeof(T) == 2 ? HM_BF16 : HM_FP32);
        if constexpr (sizeof(T) == 2) return linear_bf16_to_bf16(e,src,w,nullptr,n,dst,original);
        else return linear_bf16_to_f32(e,src,w,n,dst,original);
    };
    for (const auto &r : runs) {
        unsigned n = (r.p0+r.count)/ratio-r.p0/ratio;
        if (n <= 16) {
            pending += n;
            continue;
        }
        if (pending) {
            auto status = project(pending,true);
            if (status != HM_ENGINE_OK) return status;
            pending = 0;
        }
        auto status = project(n,false);
        if (status != HM_ENGINE_OK) return status;
    }
    return pending ? project(pending,true) : HM_ENGINE_OK;
}

static hm_engine_status_t project_compressor(Engine &e, const ModelWeights::LayerW &l,
        const uint16_t *x, std::span<const Run> runs, unsigned cr) {
    const unsigned rows = runs.back().row0+runs.back().count;
    auto project = [&]<class T>(const TensorRef &w, T *out, T *tmp) {
        auto *data = w.replicated ? out : tmp;
        auto st = project_runs(e,w,x,data,runs,1);
        if (st != HM_ENGINE_OK || w.replicated) return st;
        return allgather_columns(e,tmp,rows,w.rows,w.row_off,kKVDim,out,ShardSplit::Block32);
    };
    if (cr == 1) return project(l.comp_wkv,e.comp_in,e.tmp_bf16);
    auto st = project(l.comp_wkv,e.comp_kv_f32,e.tmp_f32);
    return st == HM_ENGINE_OK ? project(l.comp_wgate,e.comp_gate_f32,e.tmp_f32) : st;
}

static hm_engine_status_t index_queries_chunk(Engine &e, hm_context ctx, unsigned layer,
        unsigned base, unsigned row_first, unsigned count, unsigned n,
        unsigned stride, bool compact, bool candidates, unsigned cap,
        const AttentionBatch *batch, unsigned slot) {
    if (!count) return HM_ENGINE_OK;
    const unsigned step = index_chunk_step(count, cap);
    if (!step) return HM_ENGINE_E_CAPACITY;
    for (unsigned off = 0; off < count; off += step) {
        const unsigned m = std::min(step, count - off), first = row_first + off;
        if (batch) ops::multi_tables(e, batch, first, m, stride, false);
        else ops::table_fill_rows(e.seq_page_table_tmp, e.page_table_dev + slot * kPageTableStride,
                                  m, stride, stride);
        hm_index ip{};
        ip.q = reinterpret_cast<const uint8_t *>(e.index_q_packed) + size_t(first) * 32 * 68;
        ip.weights = e.index_weights + first * kIndexHeads;
        ip.lengths = e.index_lengths + first;
        ip.logits = e.index_logits;
        ip.m = m;
        ip.n = n;
        ip.pages = {e.kv_pages, e.seq_page_table_tmp, stride, e.kv_page_slot_count,
                    uint32_t(index_source_enum(layer))};
        ip.candidate_ids = compact ? e.cand_ids + (base + first) * kCandidateBlocks : nullptr;
        hm_selection sel{};
        sel.logits = ip.logits;
        sel.lengths = ip.lengths;
        sel.candidate_ids = ip.candidate_ids;
        sel.positions = reinterpret_cast<int32_t *>(e.topk_pos + (base + first) * kIndexTopK);
        sel.m = m;
        sel.n = n;
        sel.scratch = e.index_scratch;
        sel.scratch_bytes = e.index_scratch_bytes;
        if (compact) {
            if (hm_index_iu8(ctx, ip) != HM_OK || hm_select_tiled(ctx, sel) != HM_OK)
                return HM_ENGINE_E_HIP;
        } else {
            size_t blocks = size_t(m) * ((n + 7) / 8);
            if (blocks * 5 > e.tmp_f32_bytes) return HM_ENGINE_E_CAPACITY;
            auto *maxima = reinterpret_cast<uint32_t *>(e.tmp_f32);
            if (candidates) sel.block_ids = e.cand_ids + (base + first) * kCandidateBlocks;
            else sel.blocks = reinterpret_cast<uint8_t *>(maxima + blocks);
            if (hm_index_iu8_with_maxima(ctx, ip, maxima) != HM_OK ||
                hm_select_tiled_with_maxima(ctx, sel, maxima) != HM_OK) return HM_ENGINE_E_HIP;
        }
    }
    return HM_ENGINE_OK;
}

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

static hm_engine_status_t index_queries(Engine &e, unsigned layer, unsigned base, unsigned row,
        unsigned count, unsigned n, const AttentionBatch *batch, unsigned slot = 0,
        bool in_graph = false, bool is_prefill = false) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Index, e.stream);
    const bool compact = layer > kCandidateLayer, candidates = layer == kCandidateLayer;
    const unsigned cr = compress_ratio(layer), stride = index_stride(n,cr);
    if (n <= kIndexTopK) {
        ops::fill_identity_topk(e.row_pos_dev+base+row,cr,count,e.topk_pos+(base+row)*kIndexTopK,
                                candidates ? e.cand_ids+(base+row)*kCandidateBlocks : nullptr);
        return HM_ENGINE_OK;
    }
    if (!count) return HM_ENGINE_OK;
    const unsigned cap = index_chunk_rows(n,compact,cr);
    if (!cap) return HM_ENGINE_E_CAPACITY;
    const auto &root = e.owner ? *e.owner : e;
    if (dist_idx::eligible(e.dist_index, root.cfg.world_size, root.cfg.rank,
                           count, n, compact, in_graph || root.cp_capture(), is_prefill)) {
        return index_queries_dist(e, layer, base, row, count, n, cr, stride,
                                  candidates, cap, batch, slot);
    }
    return index_queries_chunk(e, ctx_of(e), layer, base, row, count, n, stride,
                               compact, candidates, cap, batch, slot);
}

// Finish every source page before scoring the layer. A query indexes only its
// own causal prefix, even when a neighbouring sequence has a longer history.
static hm_engine_status_t compress_batch(Engine &e, const ModelWeights::LayerW &l,
        unsigned layer, unsigned base, std::span<const Run> runs, const AttentionBatch *batch) {
    const unsigned cr = compress_ratio(layer), groups = batch->completed;
    auto ctx = ctx_of(e);
    auto *positions = e.row_pos_dev+base;
    if (cr == 1) {
        if (hm_compress(ctx,e.comp_in,nullptr,bf_ptr(l.comp_norm),e.comp_latent,groups,1,1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
    } else {
        unsigned compressor = layer == 2 ? 0 : layer == 8 ? 1 : 2;
        if (e.plan.spec_verify) {
            if (batch->rows > kSpecCompMaxRows) return HM_ENGINE_E_CAPACITY;
            ops::spec_comp_save(spec_comp_save_kv(e.spec_snap,compressor),
                                spec_comp_save_gate(e.spec_snap,compressor),
                                e.comp_kv_f32,e.comp_gate_f32,0,batch->rows);
        }
        ops::compress_multi(e,batch,compressor,bf_ptr(l.comp_norm));
        positions = e.group_start_dev;
    }
    if (!groups) return HM_ENGINE_OK;
    {
        step_profile::StageScope idx_prof(step_prof(e), step_profile::Stage::Index, e.stream);
        auto st = project_runs(e,l.idx_wk,e.comp_latent,e.comp_key,runs,cr);
        if (st != HM_ENGINE_OK) return st;
        if (hm_rmsnorm_bf16(ctx,e.comp_key,bf_ptr(l.idx_k_norm),e.comp_key,groups,kIndexDim,1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        ops::rope_apply(e.comp_key,positions,groups,kIndexDim,kRopeDim,layer,0);
    }
    ops::rope_apply(e.comp_latent,positions,groups,kKVDim,kRopeDim,layer,0);
    const unsigned stride = index_stride(batch->max_groups,cr);
    const unsigned cap = kSeqPageTableTmpBytes/(stride*4);
    auto *last = cr == 1 ? positions : e.group_last_dev;
    for (unsigned first = 0; first < groups; first += cap) {
        const unsigned n = std::min(cap,groups-first);
        ops::multi_tables(e,batch,first,n,stride,true,cr == 1);
        hm_kv_pages pages{e.kv_pages,e.seq_page_table_tmp,stride,e.kv_page_slot_count,
                          unsigned(source_enum(layer))};
        if (hm_kv_pack_pages(ctx,pages,last+first,e.comp_latent+first*kKVDim,
                             e.comp_key+first*kIndexDim,n) != HM_OK) return HM_ENGINE_E_HIP;
    }
    return HM_ENGINE_OK;
}

// B may project Q/K/V and compressor inputs immediately. It must see A's
// final write on this layer before it reads or overwrites any cache state.
// The CPU rendezvous keeps a wait from targeting an unrecorded HIP event.
static hm_engine_status_t cache_boundary(Engine &e, unsigned layer) {
    if (!e.pipe || e.synced_cache) return HM_ENGINE_OK;
    auto &root = e.owner ? *e.owner : e;
    auto event = static_cast<hipEvent_t>(root.cache_evt[layer]);
    auto stream = static_cast<hipStream_t>(e.stream);
    if (!e.owner && hipEventRecord(event,stream) != hipSuccess) return HM_ENGINE_E_HIP;
    auto st = e.pipe->turns.boundary(e.owner != nullptr);
    if (st != HM_ENGINE_OK) return st;
    if (e.owner && hipStreamWaitEvent(stream,event,0) != hipSuccess) return HM_ENGINE_E_HIP;
    e.synced_cache = true;
    return HM_ENGINE_OK;
}

static hm_engine_status_t pack_window(Engine &e, const ModelWeights::LayerW &L, int layer,
                                      unsigned base, unsigned rows) {
    if (e.tier1_fusions) {
        uint16_t *dfly_dst = (e.weights().dfly && (layer == 28 || layer == 32 || layer == 36))
            ? e.dfly_staged + (size_t((layer - 28) / 4) * kMaxRows + base) * kKVDim
            : nullptr;
        return ops::pack_window_fused(e.kv_full, bf_ptr(L.kv_norm), e.row_pos_dev + base, rows,
                                      layer, e.packed_qkv, dfly_dst);
    }
    auto ctx = ctx_of(e);
    if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full), bf_ptr(L.kv_norm),
                        reinterpret_cast<hm_bf16 *>(e.kv_full), rows, kKVDim, 1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    ops::rope_apply(e.kv_full, (e.row_pos_dev + base), rows, kKVDim, kRopeDim, layer, 0);
    // DFly reads the rotated BF16 latent, including its last 64 channels.
    // Stage all candidate rows and publish only the committed span after verification.
    if (e.weights().dfly && (layer == 28 || layer == 32 || layer == 36)) {
        auto *dst = e.dfly_staged + (size_t((layer-28)/4)*kMaxRows+base)*kKVDim;
        if (hipMemcpyAsync(dst, e.kv_full, size_t(rows)*kKVDim*2, hipMemcpyDeviceToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
    }
    if (hm_window_kv_quant_fp8(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full), e.packed_qkv, rows) !=
        HM_OK)
        return HM_ENGINE_E_HIP;
    return HM_ENGINE_OK;
}

// These rows supply only window keys for the first live query. The previous
// layer's pre-mix is already available. No Q, indexing, output or FFN is live.
static hm_engine_status_t do_late_kv_prologue(Engine &e, const ModelWeights::LayerW &l,
        int layer, unsigned base, const Run &run, const uint16_t *x_norm, unsigned original) {
    auto st = gather_topk(e,l.wkv,l.wkv_fp8 ? &l.wkv_scale : nullptr,x_norm,
                          run.count,e.kv_full,kKVDim,ShardSplit::Kv,original);
    if (st != HM_ENGINE_OK) return st;
    st = pack_window(e,l,layer,base,run.count);
    if (st != HM_ENGINE_OK) return st;
    if (e.owner) {
        st = cache_boundary(e,layer);
        if (st != HM_ENGINE_OK) return st;
    }
    auto *ring = e.window_ring+(size_t(run.seqslot)*kLayers+layer)*kWindow*kWindowBytes;
    ops::window_ring_update(ring,e.packed_qkv,run.p0,run.count);
    return HM_ENGINE_OK;
}

static inline int ext_draft_pick_stage(const ModelWeights &w, int layer) {
    if (w.dfly && (layer == 28 || layer == 32 || layer == 36)) return (layer - 28) / 4;
    if (w.dspine2 && (layer == 36 || layer == 32)) return layer == 36 ? 0 : 1;
    return -1;
}

hm_engine_status_t do_attention_layer(Engine &e, ModelWeights::LayerW &L, int layer,
                                      uint32_t rows, const uint16_t *x_norm,
                                      std::span<const Run> runs,
                                      uint32_t base, const uint16_t **direct,
                                      OutputReduction *reserved, ProjectionSlice slice, bool second,
                                      bool long_attn) {
    if (!slice.original) slice.original = rows;
    step_profile::StageScope attn_prof(step_prof(e), step_profile::Stage::AttnMla, e.stream);
    bool graph = reserved != nullptr;
    hm_context ctx = ctx_of(e);
    uint32_t local_heads = L.local_heads;
    int cr = compress_ratio(layer);
    bool kv_src = is_kv_source(layer);
    bool idx_src = is_index_source(layer);
    bool candidate_src = layer == kCandidateLayer;
    uint32_t src = uint32_t(source_enum(layer));
    /* qr = q_norm(wq_a(x)) */
    const bool paired = e.pair_qkv && slice.original <= 16 && L.wq_a.replicated && L.wkv.replicated &&
                        L.wq_a.dtype == DType::BF16 && L.wkv.dtype == DType::BF16 &&
                        L.wq_a.is_zip3 == L.wkv.is_zip3;
    hm_engine_status_t st = HM_ENGINE_OK;
    if (paired && e.tier1_fusions) {
        if (L.wq_a.rows != kQLora || L.wkv.rows != kKVDim ||
            L.wq_a.cols != kHidden || L.wkv.cols != kHidden) return HM_ENGINE_E_LOAD;
        auto rc = L.wq_a.is_zip3 ?
            hm_zip3_gemm_pair_bf16(ctx,x_norm,L.wq_a.zip3,L.wkv.zip3,e.qr_full,e.kv_full,
                                   rows,kQLora,kKVDim,kHidden) :
            hm_bf16_gemm_pair_bf16(ctx,x_norm,bf_ptr(L.wq_a),bf_ptr(L.wkv),e.qr_full,e.kv_full,
                                   rows,kQLora,kKVDim,kHidden);
        if (rc != HM_OK) return HM_ENGINE_E_HIP;
        uint16_t *dfly_dst = (e.weights().dfly && (layer == 28 || layer == 32 || layer == 36))
            ? e.dfly_staged + (size_t((layer - 28) / 4) * kMaxRows + base) * kKVDim
            : nullptr;
        st = ops::qnorm_and_pack_window(e.qr_full, bf_ptr(L.q_norm), e.kv_full, bf_ptr(L.kv_norm),
                                        e.row_pos_dev + base, rows, layer, e.packed_qkv, dfly_dst);
        if (st != HM_ENGINE_OK) return st;
        st = linear_bf16_to_bf16(e, e.qr_full, L.wq_b, L.wq_b_fp8 ? &L.wq_b_scale : nullptr, rows,
                                 e.q_buf, slice.original);
        if (st != HM_ENGINE_OK) return st;
    } else {
        if (paired) {
            if (L.wq_a.rows != kQLora || L.wkv.rows != kKVDim ||
                L.wq_a.cols != kHidden || L.wkv.cols != kHidden) return HM_ENGINE_E_LOAD;
            auto rc = L.wq_a.is_zip3 ?
                hm_zip3_gemm_pair_bf16(ctx,x_norm,L.wq_a.zip3,L.wkv.zip3,e.qr_full,e.kv_full,
                                       rows,kQLora,kKVDim,kHidden) :
                hm_bf16_gemm_pair_bf16(ctx,x_norm,bf_ptr(L.wq_a),bf_ptr(L.wkv),e.qr_full,e.kv_full,
                                       rows,kQLora,kKVDim,kHidden);
            if (rc != HM_OK) return HM_ENGINE_E_HIP;
        } else {
            st = gather_topk(e,L.wq_a,L.wq_a_fp8 ? &L.wq_a_scale : nullptr,x_norm,rows,e.qr_full,kQLora,
                             ShardSplit::Block32,slice.original);
            if (st != HM_ENGINE_OK) return st;
        }
        if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.qr_full), bf_ptr(L.q_norm),
                            reinterpret_cast<hm_bf16 *>(e.qr_full), rows, kQLora, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        st = linear_bf16_to_bf16(e, e.qr_full, L.wq_b, L.wq_b_fp8 ? &L.wq_b_scale : nullptr, rows,
                                 e.q_buf,slice.original);
        if (st != HM_ENGINE_OK) return st;
        /* shared 512-d latent KV + window packed copy */
        if (!paired) {
            st = gather_topk(e,L.wkv,L.wkv_fp8 ? &L.wkv_scale : nullptr,x_norm,rows,
                             e.kv_full,kKVDim,ShardSplit::Kv,slice.original);
            if (st != HM_ENGINE_OK) return st;
        }
        st = pack_window(e,L,layer,base,rows);
        if (st != HM_ENGINE_OK) return st;
    }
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
        step_profile::StageScope idx_prof(step_prof(e), step_profile::Stage::Index, e.stream);
        st = linear_bf16_to_bf16(e, e.qr_full, L.idx_wq_b, &L.idx_wq_b_scale, rows, e.index_q_bf16, slice.original);
        if (st != HM_ENGINE_OK) return st;
        ops::rope_apply_heads(e.index_q_bf16, (e.row_pos_dev + base), rows, kIndexHeads, kIndexDim,
                              kRopeDim, layer);
        ops::pack_q_index(e.index_q_bf16, reinterpret_cast<uint8_t *>(e.index_q_packed), rows);
        /* weights_proj returns BF16 then is multiplied by 1/64 (exact exponent shift). */
        uint16_t *tmp = e.tmp_bf16;
        st = linear_bf16_to_bf16(e, x_norm, L.idx_wproj, nullptr, rows, tmp, slice.original);
        if (st != HM_ENGINE_OK) return st;
        ops::scale_round_bf16_to_f32(tmp, 1.f / 64.f, e.index_weights, size_t(rows) * kIndexHeads);
        ops::fill_index_lengths((e.row_pos_dev + base), uint32_t(cr), rows, e.index_lengths);
    }
    if (kv_src) {
        st = project_compressor(e,L,x_norm,runs,cr);
        if (st != HM_ENGINE_OK) return st;
    }
    if (e.owner) {
        st = cache_boundary(e,layer);
        if (st != HM_ENGINE_OK) return st;
    }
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
    // A single descriptor layout is stable until the next index refresh.
    // Other runs, partial batches and changing YOCO spans invalidate it.
    const bool stable = e.kv_unpack_reuse && !graph &&
        (runs.size() == 1 || (multi && !base && e.plan.rows.size() == rows));
    // Serial solo splits use the same engine for both physical halves.
    // DualPipe already binds the second engine at the midpoint.
    if (second && (e.pipe || multi || runs.size() != 1)) return HM_ENGINE_E_PROTOCOL;
    auto &tag = second ? e.serial_second : e.unpacked;
    auto *bank = e.attn_kv+(second ? size_t(kSoloKvWidth)*kHeadDim : 0);
    auto *map = e.attn_idx+(second ? kSoloKvWidth : 0);
    if (!stable) tag = {};
    bool reuse = stable && tag.update(layer,multi ? kMaxSeqSlots : runs[0].seqslot,runs[0].p0,rows);
    if (multi) {
        if (!e.attention_batches || batch.rows != rows) return HM_ENGINE_E_CAPACITY;
        for (const auto &run : runs) {
            auto &a = batch.entries[&run-runs.data()];
            auto &seq = *e.slot_seq[a.slot];
            a.save = e.plan.spec_verify && !e.plan.slots[run.slot_index].kind && a.count > 1;
            for (auto [end,id] : seq.captures) {
                if (end <= a.pos || end > a.pos+a.count) continue;
                a.prefix = e.prefix_data(id);
                a.prefix_end = end;
            }
            if (kv_src) {
                st = ensure_pages(e,seq,a.pos,a.count);
                if (st != HM_ENGINE_OK) return st;
            }
        }
        // Do not mutate a descriptor after enqueue. It remains live until
        // step completion, including when an 8192-row batch is split.
        auto *desc = e.attention_batches+layer+(base ? kLayers : 0);
        if (reuse && !batch.same_layout(desc[-1])) reuse = false;
        *desc = batch;
        if (kv_src) {
            st = compress_batch(e,L,layer,base,runs,desc);
            if (st != HM_ENGINE_OK) return st;
        }
        if (idx_src) {
            const auto &plan = (e.owner ? e.owner : &e)->plan;
            const bool any_prefill = std::any_of(runs.begin(), runs.end(), [&](const Run &r) {
                return plan.slots[r.slot_index].kind == 1;
            });
            st = index_queries(e,layer,base,0,rows,batch.max_groups,desc,0,graph,any_prefill);
            if (st != HM_ENGINE_OK) return st;
            if (int stage = ext_draft_pick_stage(e.weights(), layer); stage >= 0)
                ops::multi_picks(e,desc,unsigned(stage),base);
        }
    }
    if (!multi) for (const Run &run : runs) {
        int slot = run.seqslot;
        uint32_t p0 = run.p0;
        uint32_t cnt = run.count;
        uint32_t r0 = run.row0;
        SeqState *seq = e.slot_seq[slot];
        auto copy_prefix = [&](unsigned id, size_t offset, const void *source, size_t bytes) {
            return hipMemcpyAsync(e.prefix_data(id)+offset, source, bytes, hipMemcpyDeviceToDevice,
                                  static_cast<hipStream_t>(e.stream)) == hipSuccess;
        };
        uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
        uint32_t w_end = p0 + cnt - 1;
        uint8_t *ring = e.window_ring +
                        ((size_t(slot) * kLayers + size_t(layer)) * kWindow) * kWindowBytes;
        auto *save = e.plan.spec_verify && !e.plan.slots[run.slot_index].kind && cnt > 1
            ? e.spec_snap + (size_t(layer)*kSpecBatchRows + base + r0)*kWindowBytes : nullptr;
        bool has_prefix_capture = false;
        for (auto [end,id] : seq->captures) {
            if (end > p0 && end <= p0+cnt) { has_prefix_capture = true; break; }
        }
        uint32_t n_run_est = cr > 0 ? (w_end + 1) / uint32_t(cr) : 0;
        uint32_t win_span_est = w_end - w_start + 1;
        uint32_t total_width_est = win_span_est + n_run_est;
        const bool defer_window_m1 = e.tier1_fusions && !graph && !has_prefix_capture && cnt == 1u;
        const bool defer_window_shared = e.tier1_fusions && !graph && !has_prefix_capture &&
            cnt > 1u && cnt <= kAttnBatchRows && total_width_est <= kSoloKvWidth &&
            (total_width_est <= 2 * kAttnBatchRows || (stable && n_run_est <= cnt * kIndexTopK));
        if (!graph && !defer_window_m1 && !defer_window_shared) {
            ops::window_build_temp(e.window_tmp, ring, e.packed_qkv + size_t(r0) * kWindowBytes,
                                   w_start, p0, cnt, save);
            // At a page boundary the last 128 consecutive rows are in ring order.
            for (auto [end,id] : seq->captures) {
                if (end <= p0 || end > p0+cnt) continue;
                if (!copy_prefix(id,size_t(layer)*kWindow*kWindowBytes,
                        e.window_tmp + size_t(end-kWindow-w_start)*kWindowBytes,
                        kWindow*kWindowBytes)) return HM_ENGINE_E_HIP;
            }
            ops::window_ring_update(ring, e.packed_qkv + size_t(r0) * kWindowBytes, p0, cnt);
        }
        uint32_t src_kind = src;
        // Capture ceil(M/2) pairs. On even starts an odd last row has no
        // partner yet, so decode_groups directs that pair to the scratch page.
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
                if (e.plan.spec_verify && base + r0 + cnt <= kSpecCompMaxRows)
                    ops::spec_comp_save(
                        spec_comp_save_kv(e.spec_snap, uint32_t(comp_idx)),
                        spec_comp_save_gate(e.spec_snap, uint32_t(comp_idx)), ck, cg, base+r0, cnt);
                auto *state = e.comp_state + ((size_t(slot)*3 + comp_idx)*4*kKVDim);
                ops::compression_step(ck,cg,cnt,graph ? 0 : p0,graph ? nullptr : state,
                                      graph ? nullptr : state+2*kKVDim,e.comp_kv_pairs,
                                      e.comp_gate_pairs,graph ? e.decode : nullptr,comp_idx);
                for (auto [end,id] : seq->captures) {
                    if (end <= p0 || end > p0+cnt) continue;
                    // A boundary always ends on the second row of a completed pair.
                    size_t pair = size_t(end/2-p0/2-1)*2*kKVDim;
                    size_t offset = kSpecSnapWinBytes + size_t(comp_idx)*4*kKVDim*sizeof(float);
                    constexpr size_t bytes = 2*kKVDim*sizeof(float);
                    if (!copy_prefix(id,offset, e.comp_kv_pairs+pair, bytes) ||
                        !copy_prefix(id,offset+bytes, e.comp_gate_pairs+pair, bytes)) return HM_ENGINE_E_HIP;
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
                step_profile::StageScope idx_prof(step_prof(e), step_profile::Stage::Index, e.stream);
                /* key from pre-RoPE latent */
                const auto prompt = prompt_projection(e,base+r0);
                st = linear_bf16_to_bf16(e,e.comp_latent,L.idx_wk,nullptr,gcount,e.comp_key,
                                         prompt.original/unsigned(cr));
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
            if (!graph && !e.pipe) {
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
            if (long_attn && (idx_src || kv_src)) return HM_ENGINE_E_PROTOCOL;
            // Short-context keys stay in identity order; long-context non-indexer
            // layers gather sparse e.topk_pos through the full page table.
            int stage = ext_draft_pick_stage(e.weights(), layer);
            const bool sparse_long = long_attn && cr > 0;
            const bool reuse = e.kv_unpack_reuse && layer > 2 && !idx_src &&
                               !(long_attn && is_index_source(layer - 1));
            ops::decode_gather(e,layer,src,cnt,stage,reuse,sparse_long);
            hm_attention pa{};
            pa.q = e.q_buf;
            pa.kv = e.attn_kv;
            pa.indices = e.attn_idx_batch;
            pa.positions = e.row_pos_dev;
            pa.sink = f32_ptr(L.sink);
            pa.output = e.attn_packed;
            pa.m = cnt;
            pa.heads = local_heads;
            pa.width = sparse_long ? decode_sparse_width(cr) : decode_width(cr);
            pa.n = sparse_long ? (kWindow + cnt - 1u + cnt * uint32_t(kIndexTopK))
                               : (pa.width + cnt - 1u);
            pa.layer = layer;
            if (hm_sparse_mla(ctx,pa) != HM_OK) return HM_ENGINE_E_HIP;
            continue;
        }
        if (idx_src) {
            const auto &plan = (e.owner ? e.owner : &e)->plan;
            const bool is_prefill = plan.slots[run.slot_index].kind == 1;
            st = index_queries(e,layer,base,r0,cnt,(p0+cnt)/cr,nullptr,slot,graph,is_prefill);
            if (st != HM_ENGINE_OK) return st;
        }
        if (int stage_i = ext_draft_pick_stage(e.weights(), layer); stage_i >= 0) {
            const uint32_t stage = uint32_t(stage_i);
            for (auto [end,id] : seq->captures) {
                if (end <= p0 || end > p0+cnt) continue;
                if (!copy_prefix(id,kPrefixDraftOffset+kHidden*2+stage*kIndexTopK*4,
                        e.topk_pos + size_t(base+r0+end-p0-1)*kIndexTopK,kIndexTopK*4))
                    return HM_ENGINE_E_HIP;
            }
            const bool verify = e.plan.spec_verify;
            uint32_t first = base + r0 + (verify ? 0 : cnt - 1);
            auto *dest = verify ? e.dfly_topk_save + (stage*kSpecCompMaxRows+first)*kIndexTopK
                                : seq->dfly_prev_topk + stage * kIndexTopK;
            if (hipMemcpyAsync(dest, e.topk_pos + size_t(first)*kIndexTopK,
                               size_t(verify ? cnt : 1)*kIndexTopK*4, hipMemcpyDeviceToDevice,
                               static_cast<hipStream_t>(e.stream)) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        // Unpack each key once. Queries keep their causal window and original top-k order.
        uint32_t n_run = cr > 0 ? (w_end + 1) / uint32_t(cr) : 0;
        uint32_t win_span = w_end - w_start + 1;
        uint32_t total_width = win_span + n_run;
        if (cnt > 1 && cnt <= kAttnBatchRows && total_width <= kSoloKvWidth &&
            (total_width <= 2*kAttnBatchRows || (stable && n_run <= cnt*kIndexTopK))) {
            uint32_t stride = std::min<uint32_t>(w_end + 1, kWindow) +
                              std::min<uint32_t>(n_run, kIndexTopK);
            const auto *picks = n_run > kIndexTopK ? e.topk_pos + size_t(base+r0)*kIndexTopK : nullptr;
            if (defer_window_shared) {
                st = ops::attention_kv_build_direct(
                    ring, e.packed_qkv + size_t(r0) * kWindowBytes, w_start, p0, cnt, save,
                    e.kv_pages, e.page_table_dev + size_t(slot) * kPageTableStride,
                    e.kv_page_slot_count, src_kind, n_run, bank, map, reuse);
                if (st != HM_ENGINE_OK) return st;
                st = ops::ring_update_and_shared_indices(
                    ring, e.packed_qkv + size_t(r0) * kWindowBytes, p0, cnt, e.attn_idx_batch,
                    e.row_pos_dev + base + r0, stride, w_start, win_span, uint32_t(cr), picks,
                    map);
                if (st != HM_ENGINE_OK) return st;
            } else {
                ops::attention_kv_build(e.window_tmp, win_span, e.kv_pages,
                                        e.page_table_dev + size_t(slot) * kPageTableStride,
                                        e.kv_page_slot_count, src_kind, nullptr, n_run,
                                        bank, map,reuse);
                ops::shared_kv_indices(e.attn_idx_batch, e.row_pos_dev + base + r0, cnt, stride,
                                       w_start, win_span, uint32_t(cr), picks, map);
            }
            hm_attention pa{};
            pa.q = reinterpret_cast<const hm_bf16 *>(e.q_buf + size_t(r0) * local_heads * kHeadDim);
            pa.kv = reinterpret_cast<const hm_bf16 *>(bank);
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
            // A shared bank has one stride for the whole run. Merge complete
            // tiles only: even boundaries preserve the WMMA row pairs, and
            // long_attention_rows still chooses the original small-tail kernel.
            const unsigned bulk = e.pipe ? cnt - cnt % kAttnLongRowBatch : 0;
            for (unsigned off = 0; off < cnt;) {
                if (total_width <= 2*kAttnBatchRows) pa.m = cnt;
                else if (off < bulk) pa.m = bulk;
                else pa.m = long_attention_rows(p0+off,cnt-off,cr);
                if (hm_sparse_mla(ctx, pa) != HM_OK) return HM_ENGINE_E_HIP;
                off += pa.m;
                pa.q = e.q_buf+size_t(r0+off)*local_heads*kHeadDim;
                pa.output = e.attn_packed+size_t(r0+off)*local_heads*kWindowBytes;
                pa.indices = e.attn_idx_batch+size_t(off)*stride;
                pa.positions = e.row_pos_dev+base+r0+off;
            }
        } else if (cnt > 1) {
            // With a short query at long context, cache only selected rows.
            // Per-batch window spans are bounded by rows+127, even for a tail.
            const bool selected = stable && cnt*(kWindow+kIndexTopK) <= kSoloKvWidth;
            unsigned used = 0;
            for (uint32_t off = 0; off < cnt;) {
                const LongKvBatch batch(p0 + off, cnt - off, uint32_t(cr));
                if (selected && batch.slots() > kSoloKvWidth-used) return HM_ENGINE_E_CAPACITY;
                auto *kv_batch = selected ? bank+size_t(used)*kHeadDim : e.tmp_bf16;
                auto *indices = selected ? map+off*(kWindow+kIndexTopK) : e.attn_idx_batch;
                ops::attention_kv_build_batch(
                    e.window_tmp + size_t(batch.window_start - w_start) * kWindowBytes, batch,
                    e.kv_pages, e.page_table_dev + size_t(slot) * kPageTableStride,
                    e.kv_page_slot_count, src_kind,
                    reinterpret_cast<const int32_t *>(e.topk_pos + size_t(base + r0 + off) * kIndexTopK),
                    kv_batch, indices,selected && reuse);
                used += batch.slots();
                hm_attention pa{};
                pa.q = reinterpret_cast<const hm_bf16 *>(
                    e.q_buf + size_t(r0 + off) * local_heads * kHeadDim);
                pa.kv = reinterpret_cast<const hm_bf16 *>(kv_batch);
                pa.indices = indices;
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
                if (defer_window_m1) {
                    st = ops::decode_kv_prep_m1(
                        ring, e.packed_qkv + size_t(r) * kWindowBytes, win_start, pos, e.kv_pages,
                        e.page_table_dev + size_t(slot) * kPageTableStride, e.kv_page_slot_count,
                        src_kind, topk, topk_n, bank, map, reuse);
                    if (st != HM_ENGINE_OK) return st;
                } else {
                    ops::attention_kv_build(wptr, win_count, e.kv_pages,
                                            e.page_table_dev + size_t(slot) * kPageTableStride,
                                            e.kv_page_slot_count, src_kind, topk, topk_n, bank,
                                            map,reuse);
                }
                hm_attention pa{};
                pa.q = reinterpret_cast<const hm_bf16 *>(e.q_buf + size_t(r) * local_heads * kHeadDim);
                pa.kv = reinterpret_cast<const hm_bf16 *>(bank);
                pa.indices = map;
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
        ops::attention_kv_build_multi(e,batch,layer,src,cr,base,reuse);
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
    if (e.pipe && !e.owner && e.last_span) {
        st = cache_boundary(e,layer);
        if (st != HM_ENGINE_OK) return st;
    }
    /* grouped O (V5 FP8 GEMV/WMMA) and TP BF16-wire allreduce */
    ops::unpack_fp8_rows(e.attn_packed, e.q_buf, rows * local_heads);
    uint16_t *wo_a_out = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e, L, rows, e.q_buf, wo_a_out, false, slice);
    if (st != HM_ENGINE_OK) return st;
    OutputReduction local;
    auto &reduction = reserved ? *reserved : local;
    if (!reserved) {
        st = reduction.begin(e, rows * kHidden, false, !direct);
        if (st != HM_ENGINE_OK) return st;
    }
    auto *out = e.attn_out_x + size_t(base)*kHidden;
    st = linear_bf16_to_bf16(e, wo_a_out, L.wo_b, L.wo_b_fp8 ? &L.wo_b_scale : nullptr,
                             rows, reduction.dest(out), slice.original);
    if (st != HM_ENGINE_OK) return st;
    if (reserved) return HM_ENGINE_OK;
    if (!direct || reduction.slot.tx) return reduction.finish(e, out, out, direct);
    if (direct) *direct = out;
    return allreduce_bf16_inplace(e, out, rows * kHidden);
}

/* ------------------------------- FFN ------------------------------------ */
static hm_engine_status_t do_ffn(Engine &e, ModelWeights::LayerW &L, uint32_t rows,
                                 const uint16_t *x_norm, uint32_t base, const uint16_t **direct,
                                 OutputReduction *reserved, ProjectionSlice slice) {
    // Grouped/dedup/persistent MoE APIs dispatch routed + shared together;
    // shared time is inside Stage::MoeRouted (inseparable), so these counts
    // describe combined API dispatches rather than single-kernel fusions.
    auto *prof = step_prof(e);
    step_profile::StageScope route_prof(prof, step_profile::Stage::MoeRoute, e.stream);
    hm_context ctx = ctx_of(e);
    uint32_t experts = L.experts_count;
    uint32_t topk = L.moe_topk;
    float *logits = e.gate_logits;
    if (L.gate_w.replicated) {
        if (L.gate_w.dtype == DType::F8) {
            /* MTP gate is BF16 in all published shards; keep a fail-closed path. */
            return HM_ENGINE_E_LOAD;
        }
        hm_engine_status_t st = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, logits, slice.original);
        if (st != HM_ENGINE_OK) return st;
    } else {
        float *local = e.coll_f32;
        auto ghs = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, local, slice.original);
        if (ghs != HM_ENGINE_OK) return ghs;
        auto st = allgather_columns(e,local,rows,L.gate_rows,L.gate_off,experts,logits,ShardSplit::Rows);
        if (st != HM_ENGINE_OK) return st;
    }
    OutputReduction local;
    auto &reduction = reserved ? *reserved : local;
    if (!reserved) {
        auto status = reduction.begin(e, rows * kHidden, true, !direct);
        if (status != HM_ENGINE_OK) return status;
    }
    float *partial = reduction.dest(e.moe_f32);
    if (experts == kExperts && topk == kTopK) {
        if (!L.experts_dev) return HM_ENGINE_E_HIP;
        if (slice.original >= e.grouped_min) {
            /* Zero-sync GPU routing + fused grouped MXFP4/FP8 MoE prefill for both text and vision rows. */
            // Each 4,096-row physical half is one single-read grouped pass;
            // dual lanes own disjoint full scratch in workspace_layout().
            constexpr uint32_t limit = kMoeGroupedMaxRows;
            for (uint32_t r0 = 0; r0 < rows; r0 += limit) {
                uint32_t cnt = std::min(limit, rows - r0);
                {
                    step_profile::StageScope route_call(prof, step_profile::Stage::MoeRoute, e.stream);
                    if (e.plan.n_image_rows == 0) {
                        if (hm_moe_route_topk6_fp32(ctx, logits + size_t(r0) * experts, L.gate_bias_all,
                                                    e.gate_ids, e.gate_routes, e.moe_counts, e.moe_offsets,
                                                    e.moe_jobs, cnt, experts) != HM_OK)
                            return HM_ENGINE_E_HIP;
                    } else {
                        ops::moe_route(logits + size_t(r0) * experts, L.gate_bias_all, L.gate_bias_vl_all,
                                       e.row_kind_dev + base + r0, cnt, experts, topk,
                                       e.gate_ids, e.gate_routes);
                        if (!ops::moe_bucket_jobs(e.gate_ids, e.moe_counts, e.moe_offsets, e.moe_jobs,
                                                  cnt, topk, experts))
                            return HM_ENGINE_E_HIP;
                    }
                }
                hm_moe_grouped gp{};
                gp.x = reinterpret_cast<const hm_bf16 *>(x_norm + size_t(r0) * kHidden);
                gp.expert = L.experts_dev;
                gp.offsets = e.moe_offsets;
                gp.jobs = e.moe_jobs;
                gp.routes = e.gate_routes;
                gp.scratch = e.moe_grouped_scratch;
                gp.scratch_bytes = e.grouped_bytes();
                gp.y = partial + size_t(r0) * kHidden;
                gp.m = cnt;
                gp.k = kHidden;
                gp.hidden = kMoeInter / 3;
                gp.experts = experts;
                {
                    step_profile::StageScope routed_prof(prof, step_profile::Stage::MoeRouted, e.stream);
                    auto rc = L.experts_u2_dev ? hm_moe_grouped_prefill_u2(ctx,{gp,L.experts_u2_dev}) :
                                                hm_moe_grouped_prefill(ctx,gp);
                    if (rc != HM_OK) return HM_ENGINE_E_HIP;
                    if (prof) prof->note_moe_shared_api_dispatch();
                }
            }
        } else {
            // The fused schedule takes raw routed weights and the text bias.
            // Tier-1 opt-in extends F5 to U2 dedup and M=1 persistent MoE.
            const bool fused_dedup = (e.tier1_fusions || !L.experts_u2_dev) &&
                                     !e.plan.n_image_rows && rows >= 2 && slice.original <= 16;
            const bool fused_m1 = e.tier1_fusions && !e.plan.n_image_rows &&
                                  rows == 1 && slice.original == 1;
            if (!fused_dedup && !fused_m1) {
                step_profile::StageScope route_call(prof, step_profile::Stage::MoeRoute, e.stream);
                ops::moe_route(logits,L.gate_bias_all,L.gate_bias_vl_all,e.row_kind_dev+base,rows,
                               experts,topk,e.gate_ids,e.gate_routes);
            }
            for (uint32_t r0 = 0, cnt; r0 < rows; r0 += cnt) {
                auto tile = slice.tile(r0,kDedupChunkRows);
                cnt = std::min(tile.original-tile.offset,rows-r0);
                if (tile.original > 1) {
                    hm_moe_dedup md{x_norm + size_t(r0)*kHidden, L.experts_dev, nullptr, nullptr, nullptr,
                                    e.gate_ids + size_t(r0)*topk, e.gate_routes + size_t(r0)*topk,
                                    e.moe_dedup_scratch, e.moe_dedup_bytes, partial + size_t(r0)*kHidden,
                                    cnt, kHidden, kMoeInter/3, experts, topk};
                    {
                        step_profile::StageScope routed_prof(prof, step_profile::Stage::MoeRouted, e.stream);
                        auto rc = fused_dedup
                            ? (L.experts_u2_dev
                                   ? hm_topk6_dedup_schedule_u2(ctx, logits, L.gate_bias_all,
                                                                e.gate_ids, e.gate_routes,
                                                                {md, L.experts_u2_dev}, 0)
                                   : hm_topk6_dedup_schedule(ctx, logits, L.gate_bias_all, e.gate_ids,
                                                             e.gate_routes, md, 0))
                            : (L.experts_u2_dev ? hm_moe_decode_dedup_u2(ctx, {md, L.experts_u2_dev})
                                                : hm_moe_decode_dedup(ctx, md));
                        if (rc != HM_OK) return HM_ENGINE_E_HIP;
                        if (prof) {
                            if (fused_dedup) prof->note_moe_route_api_dispatch();
                            prof->note_moe_shared_api_dispatch();
                        }
                    }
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
                {
                    step_profile::StageScope routed_prof(prof, step_profile::Stage::MoeRouted, e.stream);
                    hm_status_t mst = fused_m1
                        ? (L.experts_u2_dev
                               ? hm_moe_persistent_fast_route_u2(ctx, logits, L.gate_bias_all,
                                                                 e.gate_ids, e.gate_routes,
                                                                 {p, L.experts_u2_dev},
                                                                 e.moe_coop_blocks, 0)
                               : hm_moe_persistent_fast_route(ctx, logits, L.gate_bias_all, e.gate_ids,
                                                              e.gate_routes, p, e.moe_coop_blocks, 0))
                        : (L.experts_u2_dev
                               ? hm_moe_persistent_fast_u2(ctx, {p, L.experts_u2_dev}, e.moe_coop_blocks)
                               : hm_moe_persistent_fast(ctx, p, e.moe_coop_blocks));
                    if (mst != HM_OK) return HM_ENGINE_E_HIP;
                    if (prof) {
                        if (fused_m1) prof->note_moe_route_api_dispatch();
                        prof->note_moe_shared_api_dispatch();
                    }
                }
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

bool replicated_decode(const ModelWeights &w) {
    if (w.layers.size() < kLayers) return false;
    // A sharded HC, Q/KV, compressor or router would introduce a host collective.
    for (int layer = 0; layer < kLayers; ++layer) {
        const auto &l = w.layers[layer];
        if (!l.hc_attn_fn.replicated || !l.hc_ffn_fn.replicated || !l.gate_w.replicated ||
            !l.wq_a.replicated || !l.wkv.replicated ||
            (is_kv_source(layer) && (!l.comp_wkv.replicated ||
                (compress_ratio(layer) == 2 && !l.comp_wgate.replicated)))) return false;
    }
    return true;
}

static bool graph_eligible(const Engine &e, unsigned rows, std::span<const Run> runs) {
    return e.hip_graphs && runs.size() == 1 && e.plan.slots.size() == 1 &&
           !e.plan.slots.front().kind && !e.plan.n_image_rows &&
           e.plan.spec_verify == (rows > 1) &&
           !e.slot_seq[runs.front().seqslot]->captures.size && replicated_decode(e.w);
}

static int graph_shape(const Engine &e, unsigned rows, std::span<const Run> runs) {
    if (!graph_eligible(e, rows, runs)) return -1;
    return decode_shape(rows, runs.front().p0);
}

struct MrFfnStepState {
    bool admitted = false;
    uint32_t rows = 0;
    bool verify = false;
    std::array<uint32_t, kMrFfnMaxRuns> counts{};
    std::array<MrFfnKey, kLayers> pending_warm{};
    uint32_t pending_warm_count = 0;
};

static MrFfnLayerInfo mr_ffn_layer_info(const ModelWeights::LayerW &l) {
    return MrFfnLayerInfo{
        .hc_ffn_rows = l.hc_ffn_fn.rows,
        .experts_count = l.experts_count,
        .moe_topk = l.moe_topk,
        .hc_ffn_replicated = l.hc_ffn_fn.replicated,
        .gate_replicated = l.gate_w.replicated,
        .gate_is_fp8 = l.gate_w.dtype == DType::F8,
        .has_experts_dev = l.experts_dev != nullptr,
        .has_gate_bias = l.gate_bias_all != nullptr,
    };
}

static MrFfnBatch build_mr_ffn_batch(const Engine &e, uint32_t rows, std::span<const Run> runs,
                                     const PromptPartition &parts, const YocoPlan &yoco,
                                     bool dual) {
    MrFfnBatch b{};
    b.runs = uint32_t(runs.size());
    b.slots = uint32_t(e.plan.slots.size());
    b.rows = rows;
    b.base = 0u;
    b.live = rows;
    b.original = rows;
    b.offset = 0u;
    b.context = HM_CONTEXT_MAX;
    b.grouped_min = e.grouped_min;
    b.valid_plan = e.plan.rows.size() == rows && e.mr_ffn_graphs != nullptr;
    b.hip_graphs = e.hip_graphs;
    b.multirun_ffn_graphs = e.multirun_ffn_graphs != 0u && e.mr_ffn_graphs &&
                            e.mr_ffn_graphs->enabled();
    b.replicated = replicated_decode(e.owner ? e.owner->w : e.w);
    b.verify = e.plan.spec_verify != 0;
    b.cp = e.cp_graph;
    b.pipe = e.pipe != nullptr;
    b.dual = dual;
    b.ordered = parts.ordered || parts.cut != rows;
    b.yoco = yoco.active();
    b.image = e.plan.n_image_rows != 0;
    b.spec_replay = e.plan.spec_replay != 0;
    b.tier1_requested = e.tier1_fusions;
    b.tier1_compiled = HM_TIER1_EAGER_FUSIONS != 0;
    if (rows <= kMrFfnMaxRuns * kMrFfnMaxRunRows && rows <= e.plan.rows.size()) {
        for (uint32_t r = 0; r < rows; ++r)
            if (e.plan.rows[r].kind != 0u) {
                b.any_nonzero_row_kind = true;
                break;
            }
    }
    if (runs.size() <= kMrFfnMaxRuns && e.plan.slots.size() == runs.size()) {
        for (size_t i = 0; i < runs.size(); ++i) {
            const auto &r = runs[i];
            const auto &sm = e.plan.slots[i];
            const bool slot_ok = r.seqslot >= 0 && size_t(r.seqslot) < e.slot_seq.size() &&
                                 e.slot_seq[r.seqslot] != nullptr;
            const SeqState *seq = slot_ok ? e.slot_seq[r.seqslot] : nullptr;
            b.run[i] = MrFfnRun{
                .plan_slot = r.slot_index,
                .row = r.row0,
                .count = r.count,
                .pos = r.p0,
                .seq_id = sm.seq_id,
                .seqslot = r.seqslot,
                .kind = sm.kind,
                .active = seq != nullptr && seq->active && seq->seq_id == sm.seq_id &&
                          seq->slot == r.seqslot,
                .deferred = sm.deferred,
                .has_capture = seq != nullptr && seq->captures.size != 0u,
                .pos_matches_processed = seq != nullptr && seq->processed == r.p0,
                .prefix_target = sm.prefix.target,
                .prefix_id = sm.prefix.id,
            };
        }
    }
    return b;
}

static hm_engine_status_t run_mr_ffn_stage(Engine &e, MrFfnStepState &mr_ffn,
                                           const ModelWeights::LayerW &L, int layer, uint32_t n,
                                           bool normalized, const uint16_t *cur,
                                           OutputReduction &reduction, auto &&launch) {
    if (cur != e.h_bf16 && cur != e.h_bf16_b) return HM_ENGINE_E_PROTOCOL;
    const auto &slot = reduction.slot;
    if (slot.slot >= e.fabric_slots || !slot.tx) return HM_ENGINE_E_PROTOCOL;
    const MrFfnStage stage{
        .layer = uint32_t(layer),
        .slot = slot.slot,
        .tx = reinterpret_cast<uintptr_t>(slot.tx),
        .ffn = true,
        .engram_in_stage = false,
        .normalized = normalized,
        .buffer_b = cur == e.h_bf16_b,
        .buffer_valid = true,
        .tier1 = e.tier1_fusions,
        .u2 = L.experts_u2_dev != nullptr,
        .mapped = e.rdma_zero_copy,
    };
    MrFfnKey key{};
    const MrFfnDenyReason key_reason =
        e.mr_ffn_graphs->mode() == MrFfnMode::RowKeyed
            ? make_mr_ffn_key_from_rows(e.mr_ffn_graphs->epoch(), n, stage, mr_ffn_layer_info(L),
                                        key)
            : make_mr_ffn_key_from_counts(e.mr_ffn_graphs->epoch(), mr_ffn.counts, n,
                                          mr_ffn.verify, stage, mr_ffn_layer_info(L), key);
    if (key_reason != MrFfnDenyReason::Ok)
        return HM_ENGINE_E_PROTOCOL;
    auto destroy_exec = [](DecodeGraph &g) { return g.reset_checked() == HM_ENGINE_OK; };
    const auto res = e.mr_ffn_graphs->lookup(key);
    switch (res.action) {
    case MrFfnLookup::Hit: {
        if (!res.exec || !res.exec->exec || res.exec->tx != slot.tx) return HM_ENGINE_E_PROTOCOL;
        const auto st = res.exec->replay(e.stream);
        if (st != HM_ENGINE_OK) {
            if (!e.mr_ffn_graphs->record_replay_failure(key, destroy_exec))
                e.mr_ffn_graphs->disable_admission();
        } else {
            note_graph_replay_profile(e, *res.exec);
        }
        return st;
    }
    case MrFfnLookup::Capture: {
        if (!res.exec) return HM_ENGINE_E_PROTOCOL;
        auto &g = *res.exec;
        g.tx = slot.tx;
        hm_engine_status_t st;
        {
            step_profile::CaptureSuppressGuard cap(step_prof(e));
            st = g.begin(e.stream);
            if (st == HM_ENGINE_OK) st = g.end(e.stream, launch(&reduction));
            if (st == HM_ENGINE_OK) {
                g.profile.route_api_dispatch = cap.route_api_dispatch();
                g.profile.shared_api_dispatch = cap.shared_api_dispatch();
                g.profile.observable = cap.observable();
                if (auto *p = step_prof(e)) p->note_graph_capture();
            }
        }
        if (st != HM_ENGINE_OK) {
            if (!e.mr_ffn_graphs->abort_capture(key, destroy_exec))
                e.mr_ffn_graphs->disable_admission();
            return st;
        }
        st = g.replay(e.stream);
        if (st != HM_ENGINE_OK) {
            if (!e.mr_ffn_graphs->record_replay_failure(key, destroy_exec))
                e.mr_ffn_graphs->disable_admission();
            return st;
        }
        note_graph_replay_profile(e, g);
        return e.mr_ffn_graphs->publish_capture(key) ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
    }
    case MrFfnLookup::MissCold: {
        const hm_engine_status_t st = launch(&reduction);
        if (st == HM_ENGINE_OK && mr_ffn.pending_warm_count < kLayers)
            mr_ffn.pending_warm[mr_ffn.pending_warm_count++] = key;
        return st;
    }
    case MrFfnLookup::MissConflict:
    case MrFfnLookup::Disabled:
        return launch(&reduction);
    case MrFfnLookup::TxMismatch:
    case MrFfnLookup::Invalid:
        return HM_ENGINE_E_PROTOCOL;
    }
    return HM_ENGINE_E_PROTOCOL;
}

struct TargetBatch {
    unsigned start, count;
    uint16_t *cur, *next;
    bool normalized = false;
    std::array<Run,HM_STEP_MAX_SLOTS> storage;
    unsigned used = 0;

    TargetBatch(Engine &e, std::span<const Run> runs, unsigned base, unsigned n)
        : start(base), count(n), cur(e.h_bf16), next(e.h_bf16_b) {
        for (auto r : runs) {
            const auto lo = std::max(r.row0,base), hi = std::min(r.row0+r.count,base+n);
            if (hi <= lo) continue;
            storage[used++] = {r.slot_index,lo-base,hi-lo,r.p0+lo-r.row0,r.seqslot};
        }
    }
};

// Each stage advances only full rows to the other residual buffer. Prologues
// never swap an individual row. Lane-local scratch always starts at row zero,
// while persistent state, HC mixes and the output head retain step row indices.
static hm_engine_status_t target_stage(Engine &e, TargetBatch &batch, const YocoPlan &yoco,
        EngramPrefetch::Job &prefetch, int shape, int layer, bool ffn,
        bool long_graph = false, MrFfnStepState *mr_ffn = nullptr) {
    auto &w = e.weights();
    auto &L = w.layers[layer];
    auto ctx = ctx_of(e);
    if (!ffn && is_engram_layer(layer)) {
        step_profile::StageScope eng_prof(step_prof(e), step_profile::Stage::Engram, e.stream);
        auto off = size_t(batch.start)*kHcDim;
        auto st = apply_engram(e,layer == 1 ? 0 : 1,L.engram_wkv,L.engram_wkv_scale,
                               L.engram_q,L.engram_k,batch.count,batch.cur+off,batch.next+off,
                               prefetch,batch.start);
        if (st != HM_ENGINE_OK) return st;
        std::swap(batch.cur,batch.next);
        batch.normalized = false;
    }
    bool all_fused = true, any = false;
    const auto spans = yoco.spans(layer,batch.start,batch.count);
    for (const auto &part : spans) {
        e.last_span = &part+1 == spans.end();
        if (part.kv_only && ffn) continue;
        const unsigned base = part.first, n = part.count;
        std::span<const Run> runs(batch.storage.data(),batch.used);
        Run slice{};
        if (base != batch.start || n != batch.count) {
            if (batch.used != 1) return HM_ENGINE_E_PROTOCOL;
            slice = batch.storage.front();
            slice.p0 += base-batch.start;
            slice.count = n;
            runs = {&slice,1};
        }
        const auto source = prompt_shape(e,base,n,{batch.count,base-batch.start});
        auto *cur = batch.cur+size_t(base)*kHcDim;
        auto *next = batch.next+size_t(base)*kHcDim;
        auto *x = e.x_norm+size_t(base)*kHidden;
        auto *mix = (ffn ? e.hc_ffn24 : e.hc_attn24)+base*24;
        auto normalize = [&] {
            if (batch.normalized) return HM_ENGINE_OK;
            auto *pre = ffn ? e.hc_attn24+base*24 : layer ? e.hc_ffn24+base*24 : e.pre_mix+base*4;
            return ops::hc_pre_rmsnorm(cur,pre,ffn || layer ? 24 : 4,
                                       bf_ptr(ffn ? L.ffn_norm : L.attn_norm),n,x);
        };
        if (part.kv_only) {
            {
                step_profile::StageScope norm_prof(step_prof(e), step_profile::Stage::Norm, e.stream);
                auto st = normalize();
                if (st != HM_ENGINE_OK) return st;
            }
            {
                step_profile::StageScope attn_prof(step_prof(e), step_profile::Stage::AttnMla, e.stream);
                auto st = do_late_kv_prologue(e,L,layer,base,runs.front(),x,source.original);
                if (st != HM_ENGINE_OK) return st;
            }
            continue;
        }
        const uint16_t *result = nullptr;
        auto **direct = &result;
        auto launch = [&](OutputReduction *reserved) -> hm_engine_status_t {
            if (!ffn) {
                if (w.dspine2 && (layer == 21 || layer >= 37)) {
                    unsigned aux_slot = layer == 21 ? 0u : unsigned(layer - 36);
                    ops::hc_mean(cur, n, e.main_hidden + size_t(base) * kDspine2AuxLayers * kHidden,
                                 aux_slot * kHidden, kDspine2AuxLayers * kHidden);
                } else if (!w.has_ext_draft() && layer >= 37) {
                    ops::hc_mean(cur, n, e.main_hidden + size_t(base) * kMtpLayers * kHidden,
                                 unsigned(layer - 37) * kHidden, kMtpLayers * kHidden);
                }
            }
            hm_engine_status_t st;
            {
                step_profile::StageScope norm_prof(step_prof(e), step_profile::Stage::Norm, e.stream);
                auto &fn = ffn ? L.hc_ffn_fn : L.hc_attn_fn;
                const bool fuse_hc_sink = e.tier1_fusions && fn.replicated && fn.rows == 24u &&
                                          n <= 16u && source.original <= 16u &&
                                          !(n == 1u && source.original > 1u);
                if (fuse_hc_sink) {
                    st = ops::hc_proj_sinkhorn(cur, f32_ptr(fn), n,
                                               f32_ptr(ffn ? L.hc_ffn_scale : L.hc_attn_scale),
                                               f32_ptr(ffn ? L.hc_ffn_base : L.hc_attn_base),
                                               e.hc_mix, mix, e.hc_partial, e.hc_counters);
                    if (st != HM_ENGINE_OK) return st;
                } else {
                    st = project_hc(e, cur, fn, n, source.original);
                    if (st != HM_ENGINE_OK) return st;
                    if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix,
                                             f32_ptr(ffn ? L.hc_ffn_scale : L.hc_attn_scale),
                                             f32_ptr(ffn ? L.hc_ffn_base : L.hc_attn_base), mix,
                                             n) != HM_OK)
                        return HM_ENGINE_E_HIP;
                }
                st = normalize();
                if (st != HM_ENGINE_OK) return st;
            }
            const bool long_attn = long_graph && !ffn && !is_index_source(layer);
            return ffn ? do_ffn(e,L,n,x,base,direct,reserved,source)
                       : do_attention_layer(e,L,layer,n,x,runs,base,direct,reserved,source,
                                            !e.pipe && batch.start && e.plan.slots.size() == 1,
                                            long_attn);
        };
        hm_engine_status_t st;
        {
        step_profile::StageScope stage_prof(
            step_prof(e), ffn ? step_profile::Stage::MoeRouted : step_profile::Stage::AttnMla,
            e.stream);
        const bool stage_long_attn = long_graph && !ffn && !is_index_source(layer);
        const int stage_shape = (long_graph && !ffn && is_index_source(layer)) ? -1 : shape;
        const bool stage_mr_ffn = stage_shape < 0 && ffn && mr_ffn && mr_ffn->admitted &&
                                  !e.cp_capture() && base == 0 && batch.start == 0 &&
                                  n == batch.count && n == mr_ffn->rows;
        if (stage_shape < 0 && !stage_mr_ffn) {
            st = launch(nullptr);
        } else if (stage_mr_ffn) {
            if (source.original != n || source.offset != 0) return HM_ENGINE_E_PROTOCOL;
            OutputReduction reduction;
            st = reduction.begin(e, n * kHidden, true);
            if (st != HM_ENGINE_OK) return st;
            st = run_mr_ffn_stage(e, *mr_ffn, L, layer, n, batch.normalized, cur, reduction,
                                  launch);
            if (st != HM_ENGINE_OK) return st;
            st = reduction.finish(e, e.moe_f32, e.ffn_out_x, direct);
        } else {
            // acquire waits for the previous post reader. No transport call,
            // host wait or Engram I/O is permitted inside the capture.
            OutputReduction reduction;
            st = reduction.begin(e,n*kHidden,ffn);
            if (st != HM_ENGINE_OK) return st;
            if (e.cp_capture()) {
                st = launch(&reduction);
            } else {
                const auto &slot = reduction.slot;
                constexpr unsigned short_stride = std::size(kDecodeRows)*kLayers*2;
                constexpr unsigned long_stride = std::size(kDecodeRows)*kLayers;
                auto &gvec = stage_long_attn ? e.long_attn_graphs : e.graphs;
                const unsigned stride = stage_long_attn ? long_stride : short_stride;
                if (slot.slot >= gvec.size()/stride || !slot.tx) return HM_ENGINE_E_PROTOCOL;
                auto &graph = stage_long_attn
                    ? gvec[slot.slot*long_stride + stage_shape*kLayers + layer]
                    : gvec[slot.slot*short_stride + (stage_shape*kLayers+layer)*2 + ffn];
                const bool is_warm = ffn
                    ? (e.ffn_warmed[stage_shape] || e.warmed[stage_shape])
                    : (stage_long_attn ? e.long_attn_warmed[stage_shape] : e.warmed[stage_shape]);
                if (!is_warm) {
                    st = launch(&reduction);
                } else {
                    if (!graph.exec) {
                        graph.tx = slot.tx;
                        {
                            step_profile::CaptureSuppressGuard cap(step_prof(e));
                            st = graph.begin(e.stream);
                            if (st == HM_ENGINE_OK) st = graph.end(e.stream,launch(&reduction));
                            if (st == HM_ENGINE_OK) {
                                graph.profile.route_api_dispatch = cap.route_api_dispatch();
                                graph.profile.shared_api_dispatch = cap.shared_api_dispatch();
                                graph.profile.observable = cap.observable();
                                if (auto *p = step_prof(e)) p->note_graph_capture();
                            }
                        }
                        if (st != HM_ENGINE_OK) return st;
                    }
                    if (graph.tx != slot.tx) return HM_ENGINE_E_PROTOCOL;
                    st = graph.replay(e.stream);
                    if (st == HM_ENGINE_OK) note_graph_replay_profile(e, graph);
                }
            }
            if (st != HM_ENGINE_OK) return st;
            const void *src = ffn ? static_cast<const void *>(e.moe_f32) : e.attn_out_x;
            st = reduction.finish(e,src,ffn ? e.ffn_out_x : e.attn_out_x,direct);
        }
        if (st != HM_ENGINE_OK) return st;
        }
        bool final = ffn && layer == kLayers-1;
        bool fuse = (e.tier1_fusions ? n >= 1u : n >= 64u) && (!ffn || !is_engram_layer(layer+1));
        {
        step_profile::StageScope post_prof(step_prof(e), step_profile::Stage::Norm, e.stream);
        if (fuse) {
            auto *weight = bf_ptr(!ffn ? L.ffn_norm : final ? w.norm : w.layers[layer+1].attn_norm);
            if (hm_hc_post_collapse_rmsnorm_bf16(ctx,result,cur,mix,weight,next,x,n,kHidden,1e-20f) != HM_OK)
                return HM_ENGINE_E_HIP;
        } else {
            ops::hc_post(result,cur,mix,n,next);
            if (final) {
                st = ops::hc_pre_rmsnorm(next,mix,24,bf_ptr(w.norm),n,x);
                if (st != HM_ENGINE_OK) return st;
            }
        }
        }
        if (result != (ffn ? e.ffn_out_x : e.attn_out_x)+size_t(base)*kHidden) {
            st = record_consumed(e);
            if (st != HM_ENGINE_OK) return st;
        }
        any = true;
        all_fused &= fuse;
    }
    if (any) std::swap(batch.cur,batch.next);
    batch.normalized = any && all_fused;
    return HM_ENGINE_OK;
}

static hm_engine_status_t dual_prefill(Engine &e, TargetBatch (&batches)[2], const Run &run,
        const YocoPlan &yoco, EngramPrefetch::Job &prefetch) {
    if (!e.lane_b || !e.worker.thread.joinable()) return HM_ENGINE_E_PROTOCOL;
    auto &b = *e.lane_b;
    b.slot_seq = e.slot_seq;
    std::copy_n(e.eng_reader,2,b.eng_reader);
    auto st = ensure_pages(e,*e.slot_seq[run.seqslot],run.p0,run.count);
    if (st != HM_ENGINE_OK) return st;
    auto a_stream = static_cast<hipStream_t>(e.stream), b_stream = static_cast<hipStream_t>(b.stream);
    auto start = static_cast<hipEvent_t>(e.split_start), done = static_cast<hipEvent_t>(e.split_done);
    if (hipEventRecord(start,a_stream) != hipSuccess ||
        hipStreamWaitEvent(b_stream,start,0) != hipSuccess) return HM_ENGINE_E_HIP;
    // Retire any mapped collective results once, before either lane acquires.
    if (auto rst = retire_all_consumed(e); rst != HM_ENGINE_OK) return rst;
    PipeState pipe;
    struct PipeBinding {
        Engine &a, &b;
        PipeBinding(Engine &a_, Engine &b_, PipeState &state) : a(a_), b(b_) {
            a.pipe = b.pipe = &state;
        }
        ~PipeBinding() { a.pipe = b.pipe = nullptr; }
    } binding(e, b, pipe);
    auto compute = [&](unsigned index) {
        auto &lane = index ? b : e;
        step_profile::LaneScope lane_prof(step_prof(lane));
        ops::set_ctx(lane.stream,lane.device_error);
        for (int layer = 0; layer < kLayers; ++layer) {
            if (!yoco.spans(layer,0,run.count).size()) continue;
            lane.synced_cache = false;
            for (bool ffn : {false,true}) {
                auto status = target_stage(lane,batches[index],yoco,prefetch,-1,layer,ffn);
                // Empty spans and trailing WKV-only spans still close the same
                // phases on both ranks' lanes. No phantom collective is posted.
                if (status == HM_ENGINE_OK && !ffn) status = cache_boundary(lane,layer);
                if (status == HM_ENGINE_OK) status = pipe.turns.boundary(index);
                if (status != HM_ENGINE_OK) return pipe.turns.cancel(status);
            }
        }
        return HM_ENGINE_OK;
    };
    auto launch = [&](unsigned index) noexcept {
        try { return compute(index); }
        catch (...) { return pipe.turns.cancel(HM_ENGINE_E_CAPACITY); }
    };
    st = e.compute_lane.run(launch);
    const auto last = drain_pipe(e);
    if (hipEventRecord(done,b_stream) != hipSuccess ||
        hipStreamWaitEvent(a_stream,done,0) != hipSuccess) return HM_ENGINE_E_HIP;
    if (st != HM_ENGINE_OK) return st;
    if (last != HM_ENGINE_OK) return last;
    return record_consumed(e);
}

static hm_engine_status_t embed_rows(Engine &e, uint32_t rows) {
    auto stream = static_cast<hipStream_t>(e.stream);
    const auto &plan = e.plan;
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
    return HM_ENGINE_OK;
}

static hm_engine_status_t target_layers(Engine &e, uint32_t rows, std::span<const Run> runs,
                                         EngramPrefetch::Job &prefetch, const YocoPlan &yoco) {
    e.unpacked = e.serial_second = {};
    if (e.lane_b) e.lane_b->unpacked = {};
    const bool dual = split_prefill(e,rows);
    const auto parts = prompt_partition(e.plan,runs,rows,dual);
    int shape = graph_shape(e,rows,runs);
    // Past 512 tokens, non-CP HIP graphs capture all 40 FFN/MoE stages plus the
    // 32 non-indexer attention stages (consuming eager e.topk_pos via kPageTableStride).
    bool long_graph = false;
    if (shape < 0 && !e.cp_graph && graph_eligible(e,rows,runs)) {
        shape = decode_row_shape(rows);
        long_graph = shape >= 0;
    }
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
        d.engram[0] = prefetch.mapped[0];
        d.engram[1] = prefetch.mapped[1];
        // Pinned staging is next used by the head, after the layer reductions.
        static_assert(sizeof(d) <= 2*kSpecMaxRows*sizeof(uint32_t));
        std::memcpy(e.arg_host_buf,&d,sizeof(d));
        if (hipMemcpyAsync(e.decode,e.arg_host_buf,sizeof(d),hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
    }
    MrFfnStepState mr_ffn{};
    if (shape < 0 && !long_graph && e.mr_ffn_graphs) {
        auto batch = build_mr_ffn_batch(e, rows, runs, parts, yoco, dual);
        auto reason = check_mr_ffn_batch(batch, e.mr_ffn_graphs->mode());
        if (reason == MrFfnDenyReason::Ok) {
            const auto &layers = e.weights().layers;
            if (layers.size() < kLayers) reason = MrFfnDenyReason::BadLayer;
            else {
                for (int l = 0; l < kLayers; ++l) {
                    reason = check_mr_ffn_layer(mr_ffn_layer_info(layers[l]));
                    if (reason != MrFfnDenyReason::Ok) break;
                }
            }
        }
        if (reason == MrFfnDenyReason::Ok) {
            mr_ffn.admitted = true;
            mr_ffn.rows = rows;
            mr_ffn.verify = e.plan.spec_verify != 0;
            for (size_t i = 0; i < runs.size(); ++i) mr_ffn.counts[i] = runs[i].count;
        } else {
            e.mr_ffn_graphs->record_deny(reason);
        }
    }
    PrefillSchedule schedule{rows,parts.cut < rows ? 2u : 1u};
    TargetBatch batches[] = {{e,runs,0,parts.cut},{e,runs,parts.cut,rows-parts.cut}};
    auto execute = [&] {
        return schedule.execute([&](int layer, bool ffn, unsigned b) {
            return target_stage(e,batches[b],yoco,prefetch,shape,layer,ffn,long_graph,
                                mr_ffn.admitted ? &mr_ffn : nullptr);
        });
    };
    if (shape >= 0 && !long_graph && e.cp_graph) {
        if (!e.cp) return HM_ENGINE_E_PROTOCOL;
        auto &cp = *e.cp;
        auto &graph = cp.graphs[shape];
        step_profile::StageScope target_graph_prof(
            step_prof(e), step_profile::Stage::TargetGraph, e.stream);
        if (!graph.exec) {
            hm_engine_status_t status;
            {
                step_profile::CaptureSuppressGuard cap(step_prof(e));
                status = graph.begin(e.stream);
                if (status == HM_ENGINE_OK) {
                    cp.rows = rows;
                    cp.cursor = 0;
                    cp.capturing = true;
                    status = embed_rows(e,rows);
                    if (status == HM_ENGINE_OK) status = execute();
                    cp.capturing = false;
                    if (status == HM_ENGINE_OK && cp.cursor != kCpOps)
                        status = HM_ENGINE_E_PROTOCOL;
                    status = graph.end(e.stream,status);
                }
                if (status == HM_ENGINE_OK) {
                    graph.profile.route_api_dispatch = cap.route_api_dispatch();
                    graph.profile.shared_api_dispatch = cap.shared_api_dispatch();
                    graph.profile.observable = cap.observable();
                    if (auto *p = step_prof(e)) p->note_graph_capture();
                }
            }
            if (status != HM_ENGINE_OK) return status;
        }
        const auto status = cp.replay(e,shape,prefetch);
        if (status == HM_ENGINE_OK) note_graph_replay_profile(e, graph);
        return status;
    }
    auto status = embed_rows(e,rows);
    if (status != HM_ENGINE_OK) return status;
    if (parts.ordered) {
        if ((runs.size() > 1 && yoco.active()) || shape >= 0 || e.pipe)
            return HM_ENGINE_E_PROTOCOL;
        // Complete each tile before reusing its scratch. Persistent tensors
        // and rollback snapshots retain their indices in the original step.
        for (unsigned first = 0; first < rows;) {
            const unsigned stop = prompt_tile_end(e.plan,first);
            e.unpacked = e.serial_second = {};
            TargetBatch tile(e,runs,first,stop-first);
            for (int layer = 0; layer < kLayers; ++layer)
                for (bool ffn : {false,true}) {
                    status = target_stage(e,tile,yoco,prefetch,-1,layer,ffn);
                    if (status != HM_ENGINE_OK) return status;
                }
            first = stop;
        }
        return drain_reduction(e);
    }
    if (dual) {
        if (runs.size() != 1 || runs.front().count != rows) return HM_ENGINE_E_PROTOCOL;
        return dual_prefill(e,batches,runs.front(),yoco,prefetch);
    }
    status = execute();
    if (status != HM_ENGINE_OK) return status;
    if (mr_ffn.pending_warm_count > 0) {
        status = drain_reduction(e);
        if (status != HM_ENGINE_OK) return status;
        if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
            return HM_ENGINE_E_HIP;
        status = check_device_error(e);
        if (status != HM_ENGINE_OK) return status;
        for (uint32_t i = 0; i < mr_ffn.pending_warm_count; ++i)
            (void)e.mr_ffn_graphs->warm_after_fence(mr_ffn.pending_warm[i]);
    }
    if (shape >= 0) {
        e.ffn_warmed[shape] = true;
        if (long_graph) e.long_attn_warmed[shape] = true;
        else e.warmed[shape] = true;
    }
    return drain_reduction(e);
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
        const auto start = e.plan.rows[first].abs_pos;
        for (auto [end,id] : s.captures) {
            if (end <= start || end > start+count) continue;
            scatter(end-start,end-start-cut);
            cut = end-start;
            constexpr size_t bytes = kDflyWindowBytes/3;
            auto *dst = e.prefix_data(id)+kPrefixDflyWindow+stage*bytes;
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

// Greedy rows keep only their token and score between chunks. Sampled
// verification obtains the logits on demand and can stop at first rejection.
struct HeadProjection {
    Engine &e;
    const HeadRows &head;
    HeadChunk current{};

    hm_engine_status_t load(unsigned row, const float *&logits) {
        step_profile::StageScope prof(step_prof(e), step_profile::Stage::LmHead, e.stream);
        if (row < current.first || row-current.first >= current.count) {
            current = head_chunk(row,head.size,e.w.head_rows);
            if (!current.count || e.w.head_rows != e.w.head.rows) return HM_ENGINE_E_CAPACITY;
            const auto *src = head.source+current.first;
            const auto *input = e.x_norm+size_t(src[0])*kHidden;
            if (src[current.count-1]-src[0]+1 != current.count) {
                ops::gather_rows_bf16(e.x_norm,kHidden,e.group_start_dev+current.first,
                                      current.count,e.tmp_bf16);
                input = e.tmp_bf16;
            }
            auto st = linear_bf16_to_f32(e,input,e.w.head,current.count,e.index_logits);
            if (st != HM_ENGINE_OK) return st;
        }
        logits = e.index_logits+size_t(row-current.first)*e.w.head_rows;
        return HM_ENGINE_OK;
    }

    hm_engine_status_t prepare(unsigned *picks, bool exchange) {
        step_profile::StageScope prof(step_prof(e), step_profile::Stage::LmHead, e.stream);
        if (!head.size) return HM_ENGINE_OK;
        if (head.source[head.size-1]-head.source[0]+1 != head.size) {
            std::copy_n(head.source,head.size,e.arg_host_buf);
            if (hipMemcpyAsync(e.group_start_dev,e.arg_host_buf,head.size*sizeof(unsigned),
                               hipMemcpyHostToDevice,static_cast<hipStream_t>(e.stream)) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        if (!head.greedy) return HM_ENGINE_OK;
        const bool fuse_head_argmax =
            e.tier1_fusions && head.all_greedy && head.size <= 16u &&
            e.w.head_rows == e.w.head.rows && e.w.head.dtype == DType::BF16 &&
            e.w.head.cols == kHidden && e.w.head_rows > 0u && e.w.head_rows <= 65535u &&
            (e.w.head.is_zip3 || (uintptr_t(e.w.head.ptr) & 15u) == 0u);
        if (fuse_head_argmax) {
            const auto *src = head.source;
            const uint16_t *input = e.x_norm + size_t(src[0]) * kHidden;
            if (src[head.size - 1] - src[0] + 1 != head.size) {
                ops::gather_rows_bf16(e.x_norm, kHidden, e.group_start_dev, head.size, e.tmp_bf16);
                input = e.tmp_bf16;
            }
            auto st = ops::head_gemv_local_argmax(
                e.w.head, input, head.size, e.w.head_off, e.tmp_u32,
                reinterpret_cast<float *>(e.tmp_u32 + head.size), e.hc_counters);
            if (st != HM_ENGINE_OK) return st;
        } else {
            for (unsigned i = 0; i < head.size; i += current.count) {
                const float *logits = nullptr;
                auto st = load(i,logits);
                if (st != HM_ENGINE_OK) return st;
                ops::logits_local_argmax(logits,current.count,e.w.head_rows,e.w.head_off,
                                         e.tmp_u32+i,reinterpret_cast<float *>(e.tmp_u32+head.size+i));
            }
        }
        auto st = readback_args(e,head.size);
        if (st != HM_ENGINE_OK) return st;
        for (unsigned i = 0; i < head.size; ++i)
            if (e.arg_host_buf[i] >= kVocab) return HM_ENGINE_E_HIP;
        if (!exchange) return HM_ENGINE_OK;
        for (unsigned i = 0; i < head.size; i += kInlinePicks) {
            const unsigned n = std::min(kInlinePicks,head.size-i);
            float scores[kInlinePicks];
            std::memcpy(scores,e.arg_host_buf+head.size+i,n*sizeof(float));
            dec_cap::PickTrace tr[kInlinePicks];
            const bool cap = e.spec_telemetry.synthetic_decisions_enabled();
            st = inline_pick_batch(e,scores,e.arg_host_buf+i,n,picks+i,cap?tr:nullptr);
            if (st != HM_ENGINE_OK) return st;
            if (cap)
                for (unsigned j = 0; j < n; ++j)
                    if (head.source[i+j] < e.dec_picks.size())
                        e.dec_picks[head.source[i+j]] = tr[j];
        }
        return HM_ENGINE_OK;
    }

    hm_engine_status_t sample(unsigned row, const SeqState &seq, unsigned emitted, uint32_t *out) {
        step_profile::StageScope prof(step_prof(e), step_profile::Stage::Sampling, e.stream);
        const float *logits = nullptr;
        auto st = load(row,logits);
        if (st != HM_ENGINE_OK) return st;
        return sample_row(e,logits,e.w.head_rows,e.w.head_off,seq.sp,e.plan.step_id,
                          seq.seq_id,emitted,out);
    }
};

struct ShardedVerifyResult {
    bool handled = false;
    bool rejected = false;
    uint32_t accepted_drafts = 0;
    uint32_t count = 0;
    uint32_t tokens[kMaxDraftBlock + 1]{};
};

static hm_engine_status_t verify_sharded_unfiltered_batch(
    Engine &e, const StepPlan &plan, std::span<const Run> runs, const HeadRows &head,
    HeadProjection &projection, ShardedVerifyResult results[HM_STEP_MAX_SLOTS],
    bool track_decision) {
    constexpr uint32_t kMaxShardedRuns = kSpecQSlabRows;
    constexpr uint32_t kMaxShardedRows = 2u * kSpecQSlabRows;
    if (!e.spec_q_logits || !e.w.head_rows || e.w.head_rows > kSpecQMaxHeadRows || e.cfg.rank >= 3)
        return HM_ENGINE_OK;

    struct QRun {
        const Run *run;
        SeqState *seq;
        uint32_t first_head;
        uint32_t vrow_base;
        uint32_t remaining;
        float inv_t_p;
    };
    struct VRow {
        uint32_t head_row;
        uint32_t chunk_first;
        uint32_t draft_tok;
        float inv_t_p;
    };
    QRun qruns[kMaxShardedRuns];
    VRow vrows[kMaxShardedRows];
    uint32_t n_qruns = 0, n_vrows = 0;

    for (const auto &run : runs) {
        if (plan.slots[run.slot_index].kind == 1 || run.count <= 1u) continue;
        SeqState *s = e.slot_seq[run.seqslot];
        if (!s || !s->pending_q_sharded || s->pending_q_deterministic || !spec_unfiltered(s->sp))
            continue;
        if (run.count > kMaxDraftBlock + 1u || s->pending_q_sharded_count < run.count - 1u) continue;
        if (s->sp.max_tokens != 0 && s->emitted >= s->sp.max_tokens) continue;
        if (n_qruns >= kMaxShardedRuns || n_vrows + run.count > kMaxShardedRows) continue;
        const uint32_t first = head.offset[run.slot_index];
        if (first == UINT32_MAX || first + run.count > head.size) return HM_ENGINE_E_PROTOCOL;
        const float inv_t_p = spec_inv_temp(s->sp.temperature);
        const uint32_t rem = s->sp.max_tokens ? (s->sp.max_tokens - s->emitted) : UINT32_MAX;
        qruns[n_qruns++] = {&run, s, first, n_vrows, rem, inv_t_p};
        const auto *drafts = plan.spec_drafts + run.row0;
        for (uint32_t r = 0; r < run.count; ++r) {
            uint32_t dtok = UINT32_MAX;
            if (r + 1u < run.count) {
                dtok = drafts[r];
                if (dtok >= kVocab) return HM_ENGINE_E_PROTOCOL;
            }
            auto chunk = head_chunk(first + r, head.size, e.w.head_rows);
            if (!chunk.count) return HM_ENGINE_E_CAPACITY;
            vrows[n_vrows++] = {first + r, chunk.first, dtok, inv_t_p};
        }
    }
    if (!n_qruns) return HM_ENGINE_OK;

    static_assert(size_t(kMaxShardedRows) * sizeof(ops::SoftmaxStatsParams) <=
                  4096u * sizeof(uint32_t));
    static_assert(size_t(kMaxShardedRows) * 3u * sizeof(float) <= 4096u * sizeof(uint32_t));
    static_assert(size_t(kMaxShardedRuns) * sizeof(ops::ResidualRowParams) <=
                  4096u * sizeof(uint32_t));
    static_assert(size_t(kMaxShardedRuns) * sizeof(ops::SampleShardParams) <=
                  4096u * sizeof(uint32_t));

    auto stream = static_cast<hipStream_t>(e.stream);
    auto *h_in = reinterpret_cast<uint8_t *>(e.arg_host_buf + kMaxRows);
    auto *h_out = reinterpret_cast<uint8_t *>(e.arg_host_buf + kMaxRows + 4096);
    auto *d_in = reinterpret_cast<uint8_t *>(e.tmp_u32 + 16384);
    auto *d_out = reinterpret_cast<uint8_t *>(e.tmp_u32 + 32768);

    ShardedSoftmaxGlobal row_stats[kMaxShardedRows];
    for (uint32_t g0 = 0; g0 < n_vrows;) {
        uint32_t g1 = g0 + 1u;
        while (g1 < n_vrows && vrows[g1].chunk_first == vrows[g0].chunk_first) ++g1;
        const uint32_t g_cnt = g1 - g0;
        const float *chunk_ptr = nullptr;
        auto st = projection.load(vrows[g0].head_row, chunk_ptr);
        if (st != HM_ENGINE_OK) return st;

        auto *h_sp = reinterpret_cast<ops::SoftmaxStatsParams *>(h_in);
        uint32_t g_drafts[kMaxShardedRows];
        for (uint32_t i = 0; i < g_cnt; ++i) {
            const auto &vr = vrows[g0 + i];
            h_sp[i] = {vr.head_row - projection.current.first, UINT32_MAX, vr.draft_tok,
                       vr.inv_t_p};
            g_drafts[i] = vr.draft_tok;
        }
        auto *d_sp = reinterpret_cast<ops::SoftmaxStatsParams *>(d_in);
        auto *d_max = reinterpret_cast<float *>(d_out);
        auto *d_sum = d_max + g_cnt;
        auto *d_dl = d_sum + g_cnt;
        if (hipMemcpyAsync(d_sp, h_sp, size_t(g_cnt) * sizeof(ops::SoftmaxStatsParams),
                           hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::logits_verify_stats(e.index_logits, d_sp, g_cnt, e.w.head_rows, e.w.head_off, d_max,
                                 d_sum, d_dl);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_max, size_t(g_cnt) * 3u * sizeof(float),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, g_cnt))
            return HM_ENGINE_E_HIP;
        const auto *h_max = reinterpret_cast<const float *>(h_out);
        const auto *h_sum = h_max + g_cnt;
        const auto *h_dl = h_sum + g_cnt;
        st = exchange_softmax_stats(e, h_max, h_sum, h_dl, g_drafts, g_cnt, row_stats + g0);
        if (st != HM_ENGINE_OK) return st;
        g0 = g1;
    }

    struct ResidualTask {
        uint32_t slot_index;
        uint32_t head_row;
        uint32_t chunk_first;
        uint16_t slab_row;
        float inv_t_p, max_p, inv_z_p;
        float inv_t_q, max_q, inv_z_q;
        float p_temp, q_temp;
        double u_res;
    };
    struct BonusTask {
        uint32_t slot_index;
        uint32_t head_row;
        uint32_t chunk_first;
        float inv_t_p;
        float local_max_me;
        int owner;
        float local_target;
    };
    ResidualTask res_tasks[kMaxShardedRuns];
    BonusTask bonus_tasks[kMaxShardedRuns];
    uint32_t n_res = 0, n_bonus = 0;
    const int me = int(e.cfg.rank);

    for (uint32_t qi = 0; qi < n_qruns; ++qi) {
        const auto &qr = qruns[qi];
        const auto &run = *qr.run;
        auto *s = qr.seq;
        const auto &sp = s->sp;
        const auto *drafts = plan.spec_drafts + run.row0;
        auto &out = results[run.slot_index];
        out.handled = true;
        out.count = 0;
        for (uint32_t r = 0; r < run.count; ++r) {
            if (out.count >= qr.remaining) break;
            Rng vrng(mix64(sp.seed ^ (plan.step_id * 0x9e3779b97f4a7c15ULL) ^
                           (uint64_t(s->seq_id) << 32) ^ uint64_t(s->emitted + r) ^
                           0xD1B54A32D192ED03ULL));
            const auto &ps = row_stats[qr.vrow_base + r];
            const auto &vr = vrows[qr.vrow_base + r];
            if (r + 1u < run.count) {
                const uint32_t d = drafts[r];
                const auto &dq = s->pending_q_sharded_rows[r];
                if (dq.slab_row >= kSpecQSlabRows || !(dq.q_d > 0.0 && dq.q_d <= 1.0) ||
                    !(dq.sum_q > 0.0))
                    return HM_ENGINE_E_PROTOCOL;
                const double p_d =
                    std::isfinite(ps.draft_logit)
                        ? std::exp(double(ps.draft_logit) * double(qr.inv_t_p) - double(ps.max_v)) /
                              ps.sum_v
                        : 0.0;
                const double u = vrng.uniform01();
                if (u * dq.q_d < p_d) {
                    out.tokens[out.count++] = d;
                    if (track_decision) ++out.accepted_drafts;
                    if (sp.eos_token_id != 0 && d == sp.eos_token_id) break;
                    continue;
                }
                if (track_decision) out.rejected = true;
                res_tasks[n_res++] = {run.slot_index,
                                      vr.head_row,
                                      vr.chunk_first,
                                      dq.slab_row,
                                      qr.inv_t_p,
                                      ps.max_v,
                                      float(1.0 / ps.sum_v),
                                      spec_inv_temp(s->pending_q_temp),
                                      dq.max_q,
                                      float(1.0 / dq.sum_q),
                                      sp.temperature,
                                      s->pending_q_temp,
                                      vrng.uniform01()};
                break;
            }
            int owner = 0;
            float local_target = 0.f;
            select_sharded_owner(ps.w, ps.local_sum, vrng.uniform01(), owner, local_target);
            bonus_tasks[n_bonus++] = {run.slot_index, vr.head_row,         vr.chunk_first,
                                      qr.inv_t_p,     ps.local_max[me],    owner,
                                      local_target};
        }
    }

    for (uint32_t r0 = 0; r0 < n_res;) {
        uint32_t r1 = r0 + 1u;
        while (r1 < n_res && res_tasks[r1].chunk_first == res_tasks[r0].chunk_first) ++r1;
        const uint32_t r_cnt = r1 - r0;
        const float *chunk_ptr = nullptr;
        auto st = projection.load(res_tasks[r0].head_row, chunk_ptr);
        if (st != HM_ENGINE_OK) return st;

        auto *h_rp = reinterpret_cast<ops::ResidualRowParams *>(h_in);
        for (uint32_t i = 0; i < r_cnt; ++i) {
            const auto &rt = res_tasks[r0 + i];
            h_rp[i] = {rt.head_row - projection.current.first,
                       uint32_t(rt.slab_row),
                       rt.inv_t_p,
                       rt.max_p,
                       rt.inv_z_p,
                       rt.inv_t_q,
                       rt.max_q,
                       rt.inv_z_q,
                       0.f,
                       0u};
        }
        auto *d_rp = reinterpret_cast<ops::ResidualRowParams *>(d_in);
        auto *d_rsum = reinterpret_cast<float *>(d_out);
        if (hipMemcpyAsync(d_rp, h_rp, size_t(r_cnt) * sizeof(ops::ResidualRowParams),
                           hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::logits_residual_sum(e.index_logits, e.spec_q_logits, d_rp, r_cnt, e.w.head_rows,
                                 kSpecQMaxHeadRows, d_rsum);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_rsum, size_t(r_cnt) * sizeof(float),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, r_cnt))
            return HM_ENGINE_E_HIP;

        float r_sums[kMaxShardedRuns][3];
        st = exchange_residual_sums(e, reinterpret_cast<const float *>(h_out), r_cnt, r_sums);
        if (st != HM_ENGINE_OK) return st;

        uint32_t gpu_idx[kMaxShardedRuns], cpu_idx[kMaxShardedRuns];
        int owners[kMaxShardedRuns];
        uint32_t owned_pos[kMaxShardedRuns];
        uint32_t n_gpu = 0, n_cpu = 0, owned_count = 0;
        auto *h_srp = reinterpret_cast<ops::ResidualRowParams *>(h_in);
        for (uint32_t i = 0; i < r_cnt; ++i) {
            const double w[3] = {double(r_sums[i][0]), double(r_sums[i][1]), double(r_sums[i][2])};
            const double total = w[0] + w[1] + w[2];
            if (total > 0.0 && std::isfinite(total)) {
                float local_target = 0.f;
                int owner = 0;
                select_sharded_owner(w, r_sums[i], res_tasks[r0 + i].u_res, owner, local_target);
                const uint32_t gi = n_gpu++;
                gpu_idx[gi] = r0 + i;
                owners[gi] = owner;
                if (owner == me) {
                    const auto &rt = res_tasks[r0 + i];
                    owned_pos[owned_count] = gi;
                    h_srp[owned_count++] = {rt.head_row - projection.current.first,
                                            uint32_t(rt.slab_row),
                                            rt.inv_t_p,
                                            rt.max_p,
                                            rt.inv_z_p,
                                            rt.inv_t_q,
                                            rt.max_q,
                                            rt.inv_z_q,
                                            local_target,
                                            0u};
                }
            } else {
                cpu_idx[n_cpu++] = r0 + i;
            }
        }
        if (n_gpu > 0) {
            uint32_t local_toks[kMaxShardedRuns]{};
            if (owned_count > 0) {
                auto *d_srp = reinterpret_cast<ops::ResidualRowParams *>(d_in);
                auto *d_tok = reinterpret_cast<uint32_t *>(d_out);
                if (hipMemcpyAsync(d_srp, h_srp,
                                   size_t(owned_count) * sizeof(ops::ResidualRowParams),
                                   hipMemcpyHostToDevice, stream) != hipSuccess)
                    return HM_ENGINE_E_HIP;
                ops::logits_sample_residual(e.index_logits, e.spec_q_logits, d_srp, owned_count,
                                            e.w.head_rows, kSpecQMaxHeadRows, e.w.head_off, d_tok);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_out, d_tok, size_t(owned_count) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    !sync_producer(e, owned_count))
                    return HM_ENGINE_E_HIP;
                const auto *rtok = reinterpret_cast<const uint32_t *>(h_out);
                for (uint32_t m = 0; m < owned_count; ++m) local_toks[owned_pos[m]] = rtok[m];
            }
            uint32_t out_toks[kMaxShardedRuns]{};
            st = exchange_sharded_samples(e, owners, local_toks, nullptr, false, n_gpu, out_toks,
                                          nullptr);
            if (st != HM_ENGINE_OK) return st;
            for (uint32_t gi = 0; gi < n_gpu; ++gi) {
                auto &out = results[res_tasks[gpu_idx[gi]].slot_index];
                out.tokens[out.count++] = out_toks[gi];
            }
        }
        for (uint32_t ci = 0; ci < n_cpu; ++ci) {
            const auto &rt = res_tasks[cpu_idx[ci]];
            const float *pl = nullptr;
            st = projection.load(rt.head_row, pl);
            if (st != HM_ENGINE_OK) return st;
            st = gather_full_logits(e, pl, e.w.head_rows, e.w.head_off, e.p_raw_buf.data());
            if (st != HM_ENGINE_OK) return st;
            build_distribution(e.p_raw_buf.data(), kVocab, rt.p_temp, 0u, 1.f, e.p_probs_buf);
            st = gather_full_logits(e, e.spec_q_logits + size_t(rt.slab_row) * kSpecQMaxHeadRows,
                                    e.w.head_rows, e.w.head_off, e.p_raw_buf.data());
            if (st != HM_ENGINE_OK) return st;
            std::vector<double> q_probs;
            build_distribution(e.p_raw_buf.data(), kVocab, rt.q_temp, 0u, 1.f, q_probs);
            double z = 0.0;
            for (int t = 0; t < kVocab; ++t) {
                double rv = e.p_probs_buf[size_t(t)] > q_probs[size_t(t)]
                                ? e.p_probs_buf[size_t(t)] - q_probs[size_t(t)]
                                : 0.0;
                e.residual_buf[size_t(t)] = rv;
                z += rv;
            }
            if (!(z > 0.0) || !std::isfinite(z)) return HM_ENGINE_E_PROTOCOL;
            double u = rt.u_res * z, acc = 0.0;
            uint32_t picked = 0, last = 0;
            bool found = false;
            for (int t = 0; t < kVocab; ++t) {
                double rv = e.residual_buf[size_t(t)];
                if (rv > 0.0) last = uint32_t(t);
                acc += rv;
                if (!found && u < acc) {
                    picked = uint32_t(t);
                    found = true;
                }
            }
            auto &out = results[rt.slot_index];
            out.tokens[out.count++] = found ? picked : last;
        }
        r0 = r1;
    }

    for (uint32_t b0 = 0; b0 < n_bonus;) {
        uint32_t b1 = b0 + 1u;
        while (b1 < n_bonus && bonus_tasks[b1].chunk_first == bonus_tasks[b0].chunk_first) ++b1;
        const uint32_t b_cnt = b1 - b0;
        const float *chunk_ptr = nullptr;
        auto st = projection.load(bonus_tasks[b0].head_row, chunk_ptr);
        if (st != HM_ENGINE_OK) return st;

        int owners[kMaxShardedRuns];
        uint32_t owned_pos[kMaxShardedRuns];
        uint32_t owned_count = 0;
        auto *h_samp = reinterpret_cast<ops::SampleShardParams *>(h_in);
        for (uint32_t i = 0; i < b_cnt; ++i) {
            const auto &bt = bonus_tasks[b0 + i];
            owners[i] = bt.owner;
            if (bt.owner == me) {
                owned_pos[owned_count] = i;
                h_samp[owned_count++] = {bt.head_row - projection.current.first, bt.inv_t_p,
                                         bt.local_max_me, bt.local_target};
            }
        }
        uint32_t local_toks[kMaxShardedRuns]{};
        if (owned_count > 0) {
            auto *d_samp = reinterpret_cast<ops::SampleShardParams *>(d_in);
            auto *d_tok = reinterpret_cast<uint32_t *>(d_out);
            if (hipMemcpyAsync(d_samp, h_samp, size_t(owned_count) * sizeof(ops::SampleShardParams),
                               hipMemcpyHostToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
            ops::logits_sample_shard(e.index_logits, d_samp, owned_count, e.w.head_rows,
                                     e.w.head_off, d_tok, nullptr);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_out, d_tok, size_t(owned_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                !sync_producer(e, owned_count))
                return HM_ENGINE_E_HIP;
            const auto *rtok = reinterpret_cast<const uint32_t *>(h_out);
            for (uint32_t m = 0; m < owned_count; ++m) local_toks[owned_pos[m]] = rtok[m];
        }
        uint32_t out_toks[kMaxShardedRuns]{};
        st = exchange_sharded_samples(e, owners, local_toks, nullptr, false, b_cnt, out_toks,
                                      nullptr);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t i = 0; i < b_cnt; ++i) {
            auto &out = results[bonus_tasks[b0 + i].slot_index];
            out.tokens[out.count++] = out_toks[i];
        }
        b0 = b1;
    }
    return HM_ENGINE_OK;
}

// Keep rank-local histories in lockstep even after a client stops accepting
// callbacks. The public slot number belongs to the plan, never the KV pool.
void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token) {
    const bool eos = s.sp.eos_token_id && token == s.sp.eos_token_id;
    const bool rank0 = !engine.cfg.rank;
    // One pointer test decides whether any census work happens at all. The
    // refusal latch below is engine state and always runs.
    const bool timed = engine.spec_telemetry.enabled();
    if (rank0 && callback) {
        if (status == HM_ENGINE_OK) {
            const auto &plan = engine.plan;
            const bool known = slot < plan.slots.size() && plan.slots[slot].seq_id == s.seq_id;
            const bool prefill = known && plan.slots[slot].kind == 1;
            std::string text;
            if (!eos && !engine.omit_text) tokenizer_text(engine,s,token,&text);
            hm_token_event_t event{};
            event.seq_id = s.seq_id;
            event.slot_index = known ? slot : UINT32_MAX;
            event.token_id = token;
            event.index = s.emitted;
            event.flags = (s.emitted ? 0u : 1u) | (eos ? 2u : 0u) | (prefill ? 8u : 0u);
            event.step_id = plan.step_id;
            event.text = text.empty() ? nullptr : reinterpret_cast<const uint8_t *>(text.data());
            event.text_len = uint32_t(text.size());
            // Only the client callback call is timed, and only while telemetry is
            // enabled: a disabled engine pays one pointer test, not two clocks.
            const uint64_t t0 = timed ? engine.spec_telemetry.now_ns() : 0u;
            bool refused = false;
            try {
                refused = callback(context,&event) != 0;
            } catch (...) {
                // The callback ran and did not return. Its wall time up to the
                // throw is known; what it did with the token is not knowable, so
                // it is counted as unknown and never as a delivery outcome.
                if (timed) {
                    callback_ns += spec_telem::delta_ns(t0, engine.spec_telemetry.now_ns());
                    if (stream) ++stream->unknown;
                }
                throw;
            }
            if (timed)
                callback_ns += spec_telem::delta_ns(t0, engine.spec_telemetry.now_ns());
            // The refusal latch is engine state and always runs. The census is
            // telemetry: a disabled engine pays one pointer test, not four
            // counter updates per committed token.
            if (refused) {
                status = HM_ENGINE_E_PROTOCOL;
                if (timed) {
                    ++delivered_refused;
                    if (stream) ++stream->refused;
                }
            } else {
                if (timed) {
                    ++delivered_accepted;
                    if (stream) ++stream->accepted;
                }
            }
        } else {
            // A latched refusal suppresses this callback. The token is still
            // committed by the model and the engine status is unchanged.
            if (timed) {
                ++delivered_suppressed;
                if (stream) ++stream->suppressed;
            }
        }
    } else {
        if (timed) {
            ++delivered_unattempted;
            if (stream) ++stream->unattempted;
        }
    }
    ++s.emitted;
    s.history.append(token, engine.suffix_limit != 0,
                     engine.spec_telemetry.synthetic_decisions_enabled());
    // Counted after the append: a token whose callback threw never got here.
    if (timed && stream) ++stream->committed;
    if (eos) s.finished = true;
}

static dec_cap::DecisionRecord build_decision(Engine &e, SeqState &s, const StepPlan &plan,
                                              const SlotMeta &sm, unsigned plan_slot, uint32_t row,
                                              uint32_t token, uint8_t in_run,
                                              const dec_cap::SampleTrace *smp = nullptr) {
    dec_cap::DecisionRecord d{};
    const RowPlan &rp = plan.rows[row];
    const uint32_t prefill = sm.kind == 1 ? 1u : 0u;
    d.run = e.spec_telemetry.run_id_public();
    d.step_id = plan.step_id;
    d.step_seq = e.spec_telemetry.step_seq_public();
    d.rank = e.cfg.rank;
    d.seq_id = s.seq_id;
    d.slot = plan_slot;
    d.engine_slot = s.slot >= 0 ? uint32_t(s.slot) : UINT32_MAX;
    d.alloc_gen = s.alloc_gen;
    d.emitted = s.emitted;
    d.emitted_in_run = in_run;
    d.prior_len = s.history.end;
    d.prior_lo = s.history.chain_lo;
    d.prior_hi = s.history.chain_hi;
    d.abs_pos = rp.abs_pos;
    d.in_token = rp.token_id;
    d.kind = rp.kind;
    d.row_flags = rp.flags;
    d.mask = rp.kind == 0 ? 1u : 0u;
    d.row_index = row;
    d.rows = uint32_t(plan.rows.size());
    d.slot_index = rp.slot_index;
    d.nslots = uint32_t(plan.slots.size());
    d.token_offset = sm.pos; // slot start pos (informational)
    d.token_count = sm.token_count;
    d.plan_flags = (plan.spec_verify ? 1u : 0u) | (plan.spec_replay ? 2u : 0u) |
                   (spec_greedy(s.sp) ? 4u : 0u) | (plan.slots.size() > 1 ? 8u : 0u);
    d.spec_cell = prefill | (sm.draft_source ? 16u : 0u);
    const uint32_t page_last = rp.abs_pos / uint32_t(kWindow);
    const uint32_t pages_used = std::min<uint32_t>(page_last + 1u, uint32_t(s.pages.size()));
    d.pages_used = pages_used;
    d.page_last = page_last;
    dec_cap::fold_pages(d.pages_lo, d.pages_hi, s.pages.data(), pages_used);
    d.prefix_scope = s.prefix.scope;
    d.prefix_target = sm.prefix.target;
    d.prefix_id = sm.prefix.id;
    d.prefix_start = s.prefix_start;
    d.prefix_end = s.prefix_end;
    std::copy_n(s.cuts.begin(), dec_cap::kCuts, d.prefix_cuts);
    std::memcpy(&d.prefix_digest_lo, s.prefix.digest.data(), 8);
    std::memcpy(&d.prefix_digest_hi, s.prefix.digest.data() + 8, 8);
    d.temp_bits = dec_cap::fbits(s.sp.temperature);
    d.top_p_bits = dec_cap::fbits(s.sp.top_p);
    d.top_k = s.sp.top_k;
    d.max_tokens = s.sp.max_tokens;
    d.eos_id = s.sp.eos_token_id;
    d.sp_flags = s.sp.flags;
    d.seed = s.sp.seed;
    d.draft_source = sm.draft_source;
    d.external_source = s.external_source;
    if (row < e.dec_picks.size()) d.pick = e.dec_picks[row];
    else {
        // Missing pick is explicit absence, not invented rank-0 evidence.
        for (auto &t : d.pick.tok) t = UINT32_MAX;
        d.pick.winner = UINT32_MAX;
    }
    d.out_token = token;
    d.event_flags = (s.emitted ? 0u : 1u) | ((s.sp.eos_token_id && token == s.sp.eos_token_id) ? 2u : 0u) |
                    (prefill ? 8u : 0u);
    d.eos_hit = (s.sp.eos_token_id && token == s.sp.eos_token_id) ? 1u : 0u;
    d.tier = 1u;
    if (smp) d.smp = *smp;
    d.smp.chosen_row = row;
    d.smp.sampled = token;
    d.smp.relation = dec_cap::pick_relation(d.pick, token);
    return d;
}

hm_engine_status_t forward_execute(Engine &e, const StepPlan &input, hm_token_cb_t cb,
                                   void *cb_ctx) {
    ops::set_ctx(e.stream, e.device_error);
    if (!e.load_done || !e.fabric_ready) return HM_ENGINE_E_RDMA;
    if (&input != &e.plan) e.plan = input;
    auto &plan = e.plan;
    uint32_t rows = uint32_t(plan.rows.size());
    if (rows > uint32_t(kMaxRows)) return HM_ENGINE_E_CAPACITY;
    const bool spec_telem_on = e.spec_telemetry.enabled();
    const bool dec_capture_on = e.spec_telemetry.synthetic_decisions_enabled();
    const bool multi = plan.spec_verify && plan.slots.size() > 1;
    if (multi && !valid_spec_batch(plan)) return HM_ENGINE_E_PROTOCOL;
    if (plan.spec_verify && !multi) {
        if (plan.slots.size() != 1 || !rows || rows > kSpecMaxRows) return HM_ENGINE_E_PROTOCOL;
        for (uint32_t i = 1; i < rows; ++i)
            if (plan.rows[i].token_id != plan.spec_drafts[i - 1]) return HM_ENGINE_E_PROTOCOL;
    }
    auto step_phase = [&]() {
        bool has_decode = false, has_prefill = false;
        for (const auto &sm : plan.slots) {
            if (sm.kind == 1) has_prefill = true;
            else if (sm.kind == 0) has_decode = true;
        }
        return step_profile::classify_step_phase(has_decode, has_prefill);
    };
    auto *prof = step_prof(e);
    step_profile::StepScope step_scope(prof, prof ? step_phase() : step_profile::Phase::Decode,
                                       rows, e.stream, uint32_t(plan.slots.size()));
    if (plan.spec_verify && e.suffix_limit) {
        spec_telem::HostPhase draft_phase(e.spec_telemetry, spec_telem::Phase::Draft);
        hm_engine_status_t st;
        {
            step_profile::StageScope draft_prof(step_prof(e), step_profile::Stage::Draft,
                                                e.stream);
            st = resolve_drafts(e, plan);
        }
        if (st != HM_ENGINE_OK) return st;
        rows = uint32_t(plan.rows.size());
        if (!rows || rows > uint32_t(kMaxRows)) return HM_ENGINE_E_PROTOCOL;
    }
    /* Resolve active sequences and cancel slots in deterministic plan order. */
    for (const auto &sm : plan.slots) {
        if (sm.deferred) return HM_ENGINE_E_PROTOCOL;
        e.pending_prefix.erase(sm.seq_id);
        if (sm.kind == 3) {
            SeqState *s = seq_lookup(e, sm.seq_id, false);
            if (spec_telem_on)
                e.spec_telemetry.note_cancel(s ? s->slot : -1, s ? s->alloc_gen : 0u);
            if (s) seq_reset(e, *s);
            continue;
        }
        SeqState *s = seq_lookup(e, sm.seq_id, true);
        if (!s) return HM_ENGINE_E_CAPACITY;
        s->offer = {};
        if (sm.prefix.target || sm.prefix.id != kNoPrefix) {
            auto status = restore_prefix(e, *s, sm);
            if (status != HM_ENGINE_OK) return status;
        }
        if (sm.kind == 1 && s->emitted && s->processed) s->finished = false;
        // Greedy learned proposals are still one-hot if the target sampler changed.
        const bool learned_one_hot = plan.spec_verify && !sm.kind && sm.token_count > 1 &&
                                     !sm.draft_source && s->pending_q_deterministic;
        s->sp = sm.sp;
        s->has_sample = true;
        s->external_source = sm.kind == 1 ? sm.draft_source : 0;
        if (plan.spec_verify) {
            s->pending_q_deterministic = sm.draft_source != 0;
            if (sm.draft_source != 0) spec_q_release(e, *s);
            s->pending_draft_count = 0;
        } else if (!plan.spec_replay) {
            s->pending_draft_count = 0;
            s->pending_q_probs.clear();
            spec_q_release(e, *s);
            s->pending_q_deterministic = false;
        }
        s->pending_q_deterministic |= learned_one_hot;
    }
    if (dec_capture_on) {
        e.dec_picks.assign(size_t(rows), dec_cap::PickTrace{});
        for (auto &pt : e.dec_picks) {
            for (auto &t : pt.tok) t = UINT32_MAX;
            pt.winner = UINT32_MAX;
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
    if (spec_telem_on) {
        e.spec_telemetry.begin_plan(uint32_t(plan.rows.size()));
        for (const auto &run : runs) {
            const auto &sm = plan.slots[run.slot_index];
            if (sm.kind != 0) continue;
            const auto *s = e.slot_seq[run.seqslot];
            if (!s) continue;
            bool emits = false;
            for (uint32_t r = 0; r < run.count; ++r)
                emits |= spec_telem::row_emitting(plan.rows[run.row0 + r].flags);
            if (!emits) continue;
            const uint32_t proposed =
                plan.spec_verify && run.count > 1u ? run.count - 1u : 0u;
            spec_telem::DraftSource source = spec_telem::DraftSource::None;
            if (proposed > 0u) {
                if (sm.draft_source == HM_DRAFT_SOURCE_SUFFIX)
                    source = spec_telem::DraftSource::Suffix;
                else if (sm.draft_source >= HM_DRAFT_SOURCE_TEMPLATE)
                    source = spec_telem::DraftSource::External;
                else if (e.w.dspine2)
                    source = spec_telem::DraftSource::DSpine2;
                else if (e.w.dfly)
                    source = spec_telem::DraftSource::DFly;
                else
                    source = spec_telem::DraftSource::DSpark;
            }
            const uint32_t slot = s->slot >= 0 && uint32_t(s->slot) < spec_telem::kMaxSlots
                                      ? uint32_t(s->slot)
                                      : std::numeric_limits<uint32_t>::max();
            e.spec_telemetry.add_stream(slot, proposed, run.count, spec_greedy(sm.sp), source,
                                        s->alloc_gen);
        }
    }
    /* Snapshot sequence KV state before a speculative verification batch. */
    struct Snapshot {
        std::optional<SpecPages> pages;
        int64_t hist[3];
    } snapshots[HM_STEP_MAX_SLOTS];
    if (plan.spec_verify) {
        step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                               e.stream);
        auto stream = static_cast<hipStream_t>(e.stream);
        for (const auto &run : runs) {
            if (plan.slots[run.slot_index].kind || run.count == 1) continue;
            auto &snap = snapshots[run.slot_index];
            auto &seq = *e.slot_seq[run.seqslot];
            snap.pages.emplace(seq.pages, run.p0, run.count);
            std::copy_n(seq.eng_hist, 3, snap.hist);
            if (hipMemcpyAsync(e.spec_snap + kJournalBytes + run.slot_index*kSpecSnapCompBytes,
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
            const auto &row = plan.rows[run.row0+i];
            if (row.abs_pos < seq.history.end) {
                if (i || seq.history.end != row.abs_pos+1 || seq.history.at(row.abs_pos) != row.token_id)
                    return HM_ENGINE_E_PROTOCOL;
                continue;
            }
            seq.history.append(row.token_id, e.suffix_limit != 0, dec_capture_on);
            const uint32_t end = seq.history.end;
            if (end > seq.prefix_end || end%kWindow) continue;
            static_assert(TokenHistory::capacity%kWindow == 0);
            auto *page = seq.history.tokens.data()+(end-kWindow)%TokenHistory::capacity;
            if (!chain_page(seq.prefix.digest, page)) return HM_ENGINE_E_PROTOCOL;
            if (seq.target(end)) {
                auto id = reserve_prefix(e,seq);
                if (id == UINT32_MAX) return HM_ENGINE_E_HIP;
                if (id != kNoPrefix) {
                    if (seq.captures.size >= kPrefixTargets) return HM_ENGINE_E_PROTOCOL;
                    seq.captures.entries[seq.captures.size++] = {end,id};
                }
            }
        }
    }
    if (rows == 0) return HM_ENGINE_OK;
    /* Device row metadata: stage into disjoint pinned arg_host_buf tail when
     * rows <= kAttnBatchRows so decode/verify avoid 5 pageable stack H2Ds. */
    static_assert(sizeof(DecodeState) <= 128u);
    static_assert(sizeof(DecodeState) <= kDecodeMetaOff);
    std::array<uint32_t,kMaxRows> pos_stack, tok_stack, erow_stack;
    std::array<uint8_t,kMaxRows> kind_stack, valid_stack;
    const bool pinned_meta = e.arg_host_buf && rows <= kAttnBatchRows;
    uint32_t *pos = pos_stack.data(), *tok = tok_stack.data(), *erow = erow_stack.data();
    uint8_t *kind = kind_stack.data(), *valid = valid_stack.data();
    if (pinned_meta) {
        auto *meta_base = reinterpret_cast<uint8_t *>(e.arg_host_buf) + kDecodeMetaOff;
        pos = reinterpret_cast<uint32_t *>(meta_base);
        tok = pos + rows;
        erow = tok + rows;
        kind = reinterpret_cast<uint8_t *>(erow + rows);
        valid = kind + rows;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        if (plan.rows[r].token_id >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
        pos[r] = plan.rows[r].abs_pos;
        tok[r] = plan.rows[r].token_id;
        kind[r] = uint8_t(plan.rows[r].kind);
        erow[r] = plan.rows[r].image_embed_row == UINT32_MAX ? 0 : plan.rows[r].image_embed_row;
        valid[r] = plan.rows[r].kind == 0 ? 1 : 0;
    }
    auto stream = static_cast<hipStream_t>(e.stream);
    if (hipMemcpyAsync(e.row_pos_dev, pos, size_t(rows) * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_token_dev, tok, size_t(rows) * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_kind_dev, kind, rows, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_embed_row_dev, erow, size_t(rows) * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.row_mask_dev, valid, rows, hipMemcpyHostToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;

    /* Engram n-gram hashes for layers 1 and 14 over the row stream. */
    if (!e.eng_reader[0] || !e.eng_reader[1] || !e.engram_token_map) return HM_ENGINE_E_LOAD;
    auto &eng_prefetch = e.prefetch.next();
    {
        step_profile::StageScope engram_prof(step_prof(e), step_profile::Stage::Engram,
                                             e.stream);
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
            for (auto [end,id] : s->captures)
                if (pos[r]+1 == end) std::copy_n(s->eng_hist,3,e.prefixes[id].eng_hist);
        }
        /* Start async Engram NVMe prefetch for layers 1 and 14 behind embedding + layer 0. */
        e.prefetch.post(rows);
    }
    hm_engine_status_t st;
    auto &first_seq = *e.slot_seq[runs.front().seqslot];
    const YocoPlan yoco(plan,runs.front().p0,first_seq.prefix_end,e.yoco_skip,first_seq.cuts);
    // Client callback wall time is not engine work. Transfer it to telemetry on
    // every exit, after the verify scope has stopped, so a failure exit cannot
    // leave client time inside verify_ms. Only intervals that intersected a
    // verify scope are subtracted; the rest is published as callback_ms alone.
    // Declared before verify_phase so the transfer runs after that scope stops.
    struct CallbackTimeScope {
        Engine &e;
        TokenSink *sink = nullptr;
        bool in_verify = false;
        bool done = false;
        explicit CallbackTimeScope(Engine &eng) : e(eng) {}
        CallbackTimeScope(const CallbackTimeScope &) = delete;
        CallbackTimeScope &operator=(const CallbackTimeScope &) = delete;
        ~CallbackTimeScope() { flush(); }
        void flush() {
            if (done) return;
            done = true;
            if (!sink) return;
            const uint64_t ns = sink->callback_ns;
            if (!ns) return;
            if (in_verify) e.spec_telemetry.exclude_phase_ns(spec_telem::Phase::Verify, ns);
            else e.spec_telemetry.add_callback_ns(ns);
        }
    } cb_time{e};
    cb_time.in_verify = plan.spec_verify;
    // Publishes what one stream's emit loop was observed to do when that loop
    // does not complete. TokenSink::emit already counted every event as it
    // happened, so an exception cannot erase it; this only decides where those
    // facts go. Never throws while unwinding.
    struct StreamObservation {
        Engine &e;
        TokenSink &sink;
        // Not initialised here: a disabled engine must not pay for a census it
        // never fills. arm() initialises it before any event can be counted,
        // and publish() only reads it while armed.
        spec_telem::StreamCensus census;
        uint32_t slot = 0;
        uint64_t alloc_gen = 0;
        bool prefill = false;
        bool armed = false;
        bool done = false;
        StreamObservation(Engine &eng, TokenSink &s) : e(eng), sink(s) {}
        StreamObservation(const StreamObservation &) = delete;
        StreamObservation &operator=(const StreamObservation &) = delete;
        ~StreamObservation() {
            try {
                publish();
            } catch (...) {
            }
        }
        void arm(uint32_t sl, uint64_t gen, bool is_prefill) {
            census = spec_telem::StreamCensus{};
            slot = sl;
            alloc_gen = gen;
            prefill = is_prefill;
            armed = true;
            done = false;
            sink.stream = &census;
        }
        // The stream completed through its ordinary telemetry call: its census
        // is already folded, so nothing is published for it.
        void complete() {
            done = true;
            armed = false;
            sink.stream = nullptr;
        }
        void publish() {
            if (!armed || done) return;
            done = true;
            armed = false;
            sink.stream = nullptr;
            if (prefill) e.spec_telemetry.note_prefill_stream(slot, census);
            else e.spec_telemetry.note_stream_observed(slot, alloc_gen, census);
        }
    };
    spec_telem::HostPhase verify_phase(
        e.spec_telemetry, plan.spec_verify ? spec_telem::Phase::Verify : spec_telem::Phase::None);
    st = target_layers(e,rows,runs,eng_prefetch,yoco);
    if (st != HM_ENGINE_OK) return st;
    if (yoco.active())
        first_seq.pruned_target = runs.front().p0+rows < plan.slots[0].total_prompt_tokens ?
                                  plan.slots[0].total_prompt_tokens : 0;
    const bool dspine2_pre_save = bool(e.w.dspine2) && plan.spec_verify;
    if (e.w.dfly || dspine2_pre_save) {
        step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                               e.stream);
        if (e.w.dspine2 && e.dspine2_batch_save) {
            Dspine2SaveRequest saves[HM_STEP_MAX_SLOTS];
            size_t save_count = 0;
            for (const auto &run : runs) {
                if (plan.spec_verify && !plan.slots[run.slot_index].kind) continue;
                for (auto frame : yoco.spans(kLayers-1,run.row0,run.count)) {
                    if (frame.kv_only) continue;
                    if (save_count >= HM_STEP_MAX_SLOTS) return HM_ENGINE_E_CAPACITY;
                    saves[save_count++] = {e.slot_seq[run.seqslot], frame.first, frame.count};
                }
            }
            if (save_count) {
                st = dspine2_save_predecessor_batch(e, {saves, save_count});
                if (st != HM_ENGINE_OK) return st;
            }
        } else {
            for (const auto &run : runs) {
                if (plan.spec_verify && !plan.slots[run.slot_index].kind) continue;
                for (auto frame : yoco.spans(kLayers-1,run.row0,run.count)) {
                    if (frame.kv_only) continue;
                    st = e.w.dspine2
                             ? dspine2_save_predecessor(e, *e.slot_seq[run.seqslot], frame.first, frame.count)
                             : save_predecessor(e, *e.slot_seq[run.seqslot], frame.first, frame.count);
                    if (st != HM_ENGINE_OK) return st;
                }
            }
        }
    }
    st = check_device_error(e);
    if (st != HM_ENGINE_OK) return st;
    bool spec_any = false;
    for (const auto &sm : plan.slots)
        if (sm.kind != 3 && (sm.sp.flags & 1u)) spec_any = true;
    {
    step_profile::StageScope draft_seed_prof(step_prof(e), step_profile::Stage::Draft, e.stream);
    if (!plan.spec_verify && !e.w.has_ext_draft() && (spec_any || cache_prefill) && rows > 0) {
        for (auto span : yoco.seeds(rows)) {
            // An unaligned chunk can round a seed block into dead rows.
            // Preserve the original GEMM shape without reading stale taps.
            if (yoco.active())
                for (auto gap : yoco.seed_padding(span)) {
                    constexpr unsigned stride = kMtpLayers*kHidden;
                    ops::fill_zero(e.main_hidden+size_t(gap.first)*stride,size_t(gap.count)*stride*2);
                }
            st = mtp_seed(e,span.count,row_seqslot,span.first);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    if (plan.spec_verify && !e.w.has_ext_draft() && (spec_any || cache_prefill)) {
        for (const auto &run : runs) {
            if (plan.slots[run.slot_index].kind != 1) continue;
            st = mtp_seed(e, run.count, row_seqslot, run.row0);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    }
    const bool defer_dspine2_capture = bool(e.w.dspine2) && !dspine2_pre_save;
    if (cache_prefill && !defer_dspine2_capture) {
        step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                               e.stream);
        for (const auto &run : runs) {
            auto &seq = *e.slot_seq[run.seqslot];
            for (auto [end,id] : seq.captures) {
                if (yoco.active()) {
                    auto live = yoco.spans(kLayers-1,end-run.p0-1,1);
                    if (live.size() != 1 || live.begin()->kv_only) return HM_ENGINE_E_PROTOCOL;
                }
                st = capture_prefix(e, seq, id, run.row0 + end-run.p0-1);
                if (st != HM_ENGINE_OK) return st;
            }
            seq.captures.size = 0;
            if (run.p0+run.count >= seq.prefix_end) {
                seq.cuts = {};
                seq.prefix_end = 0;
            }
        }
    }
    TokenSink sink{e,cb,cb_ctx};
    cb_time.sink = &sink;
    auto note_decision = [&](SeqState &s, unsigned slot_i, uint32_t row, uint32_t tok,
                             uint8_t in_run, const dec_cap::SampleTrace *smp = nullptr) {
        if (!dec_capture_on || row >= plan.rows.size() || slot_i >= plan.slots.size()) return;
        e.spec_telemetry.note_decision(
            build_decision(e, s, plan, plan.slots[slot_i], slot_i, row, tok, in_run, smp));
    };
    StreamObservation observed{e, sink};
    DraftRequest requests[kSpecSlots];
    unsigned pending = 0, prefill_ready = 0;
    auto finish = [&]() {
        const unsigned next_active = std::min(kSpecSlots, decodes + prefill_ready);
        hm_engine_status_t status;
        {
            step_profile::StageScope draft_prof(step_prof(e), step_profile::Stage::Draft,
                                                e.stream);
            spec_telem::HostPhase proposal_phase(
                e.spec_telemetry, pending ? spec_telem::Phase::Proposal : spec_telem::Phase::None);
            status = propose_batch(e, {requests,pending}, next_active, plan.step_id);
        }
        if (status != HM_ENGINE_OK) return status;
        status = check_device_error(e);
        if (status != HM_ENGINE_OK || sink.status != HM_ENGINE_OK)
            return status != HM_ENGINE_OK ? status : sink.status;
        if (prof) {
            const auto pst = step_profile::seal_step(
                step_scope, step_phase(), rows, uint32_t(plan.slots.size()), HM_ENGINE_OK,
                HM_ENGINE_E_HIP);
            if (pst != HM_ENGINE_OK) return pst;
        }
        return HM_ENGINE_OK;
    };
    HeadRows head;
    if (!head.build(plan)) return HM_ENGINE_E_PROTOCOL;
    uint32_t picks[kMaxRows];
    HeadProjection projection{e,head};
    {
        step_profile::StageScope lm_prof(step_prof(e), step_profile::Stage::LmHead, e.stream);
        st = projection.prepare(picks,multi || !plan.spec_verify);
    }
    if (st != HM_ENGINE_OK) return st;
    if (plan.spec_verify) {
        if (!multi && head.size != rows) return HM_ENGINE_E_PROTOCOL;
        ShardedVerifyResult sharded_results[HM_STEP_MAX_SLOTS]{};
        Dspine2SaveRequest pending_dspine2_saves[HM_STEP_MAX_SLOTS]{};
        size_t pending_dspine2_save_count = 0;
        {
            step_profile::StageScope samp_prof(step_prof(e), step_profile::Stage::Sampling,
                                               e.stream);
            st = verify_sharded_unfiltered_batch(e, plan, runs, head, projection, sharded_results,
                                                spec_telem_on);
        }
        if (st != HM_ENGINE_OK) return st;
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
            spec_telem::VerifierDecision decision;
            uint32_t remaining = UINT32_MAX;
            auto &emitted_tokens = e.emitted_buf;
            emitted_tokens.clear();
            SpecVerifyMode vmode = SpecVerifyMode::Missing;
            bool greedy = false;
            bool dec_sharded = false;
            {
            step_profile::StageScope samp_prof(step_prof(e), step_profile::Stage::Sampling,
                                               e.stream);
            vmode = spec_verify_mode(
                sp, s->pending_q_deterministic, s->pending_q_probs.size(), prefill ? 1 : count,
                s->sharded_q_count(), uint32_t(s->pending_q_sparse.size()));
            if (vmode == SpecVerifyMode::Missing) return HM_ENGINE_E_PROTOCOL;
            greedy = vmode == SpecVerifyMode::Greedy;
            if (sp.max_tokens != 0) {
                if (s->emitted >= sp.max_tokens) return HM_ENGINE_E_PROTOCOL;
                remaining = sp.max_tokens - s->emitted;
            }
            unsigned first = head.offset[run.slot_index];
            if (prefill) {
                uint32_t token = 0;
                if (greedy) token = picks[first];
                else {
                    st = projection.sample(first,*s,s->emitted,&token);
                    if (st != HM_ENGINE_OK) return st;
                }
                emitted_tokens.push_back(token);
            } else if (greedy && multi) {
                const auto *target = picks + first;
                unsigned accepted = greedy_commit_count(target, drafts, count, remaining, sp.eos_token_id);
                emitted_tokens.assign(target, target+accepted);
                if (spec_telem_on)
                    decision = spec_telem::decision_from_tokens(
                        drafts, count > 1u ? count - 1u : 0u, emitted_tokens.data(),
                        uint32_t(emitted_tokens.size()));
            } else if (greedy) {
                st = greedy_verify_picks(e, plan, remaining, sp.eos_token_id);
                if (st != HM_ENGINE_OK) return st;
                if (spec_telem_on)
                    decision = spec_telem::decision_from_tokens(
                        drafts, count > 1u ? count - 1u : 0u, emitted_tokens.data(),
                        uint32_t(emitted_tokens.size()));
            } else if (vmode == SpecVerifyMode::OneHot || count == 1) {
                st = verify_one_hot({drafts,count-1},remaining,sp.eos_token_id,emitted_tokens,
                    [&](unsigned r, uint32_t *token) {
                        return projection.sample(first+r,*s,s->emitted+r,token);
                    });
                if (st != HM_ENGINE_OK) return st;
                if (spec_telem_on)
                    decision = spec_telem::decision_from_tokens(
                        drafts, count > 1u ? count - 1u : 0u, emitted_tokens.data(),
                        uint32_t(emitted_tokens.size()));
            } else if (sharded_results[run.slot_index].handled) {
                dec_sharded = true;
                const auto &sr = sharded_results[run.slot_index];
                emitted_tokens.assign(sr.tokens, sr.tokens + sr.count);
                if (spec_telem_on) {
                    decision.valid = true;
                    decision.rejected = sr.rejected;
                    decision.accepted = sr.accepted_drafts;
                }
            } else {
                if (s->pending_q_sharded && s->pending_q_probs.size() < size_t(count - 1) * kVocab) {
                    s->pending_q_probs.clear();
                    s->pending_q_probs.reserve(size_t(count - 1) * kVocab);
                    for (uint32_t qr = 0; qr + 1 < count; ++qr) {
                        uint16_t slab = s->pending_q_sharded_rows[qr].slab_row;
                        if (slab >= kSpecQSlabRows || !e.spec_q_logits) return HM_ENGINE_E_PROTOCOL;
                        st = gather_full_logits(e, e.spec_q_logits + size_t(slab) * kSpecQMaxHeadRows,
                                                e.w.head_rows, e.w.head_off, e.p_raw_buf.data());
                        if (st != HM_ENGINE_OK) return st;
                        build_distribution(e.p_raw_buf.data(), kVocab, s->pending_q_temp, 0u, 1.f,
                                           e.p_probs_buf);
                        s->pending_q_probs.insert(s->pending_q_probs.end(), e.p_probs_buf.begin(),
                                                  e.p_probs_buf.end());
                    }
                }
                auto &p_probs = e.p_probs_buf;
                auto &residual = e.residual_buf;
                if (spec_telem_on) decision.valid = true;
                const uint32_t want = std::min<uint32_t>(count, remaining);
                uint32_t r0 = 0;
                bool stop = false;
                while (r0 < want && !stop) {
                    const float *logits = nullptr;
                    st = projection.load(first+r0,logits);
                    if (st != HM_ENGINE_OK) return st;
                    const uint32_t avail = projection.current.count -
                        ((first+r0) - projection.current.first);
                    const uint32_t g = std::min<uint32_t>(
                        {want-r0, avail, kMaxBatchLogitsRows});
                    auto &batch = e.p_raw_batch_buf;
                    if (batch.size() < size_t(g)*kVocab) batch.resize(size_t(g)*kVocab);
                    auto verify_one_row = [&](uint32_t j, uint32_t &out_tok,
                                              bool &out_accepted) -> hm_engine_status_t {
                        const uint32_t r = r0 + j;
                        const float *p_raw = batch.data() + size_t(j) * kVocab;
                        build_distribution(p_raw, kVocab, sp.temperature, sp.top_k, sp.top_p,
                                           p_probs);
                        Rng vrng(mix64(sp.seed ^ (plan.step_id * 0x9e3779b97f4a7c15ULL) ^
                                       (uint64_t(s->seq_id) << 32) ^ uint64_t(s->emitted + r) ^
                                       0xD1B54A32D192ED03ULL));
                        if (r + 1 < count) {
                            uint32_t d = drafts[r];
                            if (d >= kVocab) return HM_ENGINE_E_PROTOCOL;
                            if (!s->pending_q_sparse.empty()) {
                                if (r >= s->pending_q_sparse.size()) return HM_ENGINE_E_PROTOCOL;
                                const auto &sq = s->pending_q_sparse[r];
                                double qd = 0.0;
                                for (uint32_t ci = 0; ci < sq.count; ++ci) {
                                    if (sq.ids[ci] == d) { qd = sq.probs[ci]; break; }
                                }
                                if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;
                                double u = vrng.uniform01();
                                if (u * qd < p_probs[d]) {
                                    out_tok = d;
                                    out_accepted = true;
                                    return HM_ENGINE_OK;
                                }
                                std::copy(p_probs.begin(), p_probs.end(), residual.begin());
                                for (uint32_t ci = 0; ci < sq.count; ++ci) {
                                    uint32_t tid = sq.ids[ci];
                                    if (tid < uint32_t(kVocab)) {
                                        double rv = residual[tid] - sq.probs[ci];
                                        residual[tid] = rv > 0.0 ? rv : 0.0;
                                    }
                                }
                                double z = 0.0;
                                for (int t = 0; t < kVocab; ++t) z += residual[t];
                                if (!(z > 0.0) || !std::isfinite(z)) return HM_ENGINE_E_PROTOCOL;
                                out_tok = sample_distribution(residual, vrng);
                                out_accepted = false;
                                return HM_ENGINE_OK;
                            }
                            if (s->pending_q_probs.size() < size_t(r + 1) * kVocab)
                                return HM_ENGINE_E_PROTOCOL;
                            const double *qp = &s->pending_q_probs[size_t(r) * kVocab];
                            double qd = qp[d];
                            if (!(qd > 0 && qd <= 1)) return HM_ENGINE_E_PROTOCOL;
                            double u = vrng.uniform01();
                            if (u * qd < p_probs[d]) {
                                out_tok = d;
                                out_accepted = true;
                                return HM_ENGINE_OK;
                            }
                            double z = 0.0;
                            for (int t = 0; t < kVocab; ++t) {
                                double qv = qp[t];
                                double rv = p_probs[t] > qv ? p_probs[t] - qv : 0.0;
                                residual[t] = rv;
                                z += rv;
                            }
                            if (!(z > 0.0) || !std::isfinite(z)) return HM_ENGINE_E_PROTOCOL;
                            out_tok = sample_distribution(residual, vrng);
                            out_accepted = false;
                            return HM_ENGINE_OK;
                        }
                        /* Row V - 1 samples a pure target bonus token (no proposal). */
                        out_tok = sample_distribution(p_probs, vrng);
                        out_accepted = false;
                        return HM_ENGINE_OK;
                    };

                    if (use_cyclic_spec_verify(e, g)) {
                        const uint32_t first_j = (e.cfg.rank + 3u - (r0 % 3u)) % 3u;
                        st = gather_full_logits_batch_owned(e, logits, g, e.w.head_rows,
                                                            e.w.head_off, first_j,
                                                            HM_RDMA_WORLD_SIZE, batch.data());
                        if (st != HM_ENGINE_OK) return st;
                        st = cyclic_verify_exchange(e, r0, g, count, remaining, sp.eos_token_id,
                                                    verify_one_row, emitted_tokens, stop,
                                                    spec_telem_on ? &decision : nullptr);
                        if (st != HM_ENGINE_OK) return st;
                    } else {
                        st = gather_full_logits_batch(e, logits, g, e.w.head_rows, e.w.head_off,
                                                      batch.data());
                        if (st != HM_ENGINE_OK) return st;
                        for (uint32_t j = 0; j < g; ++j) {
                            const uint32_t r = r0 + j;
                            if (emitted_tokens.size() >= remaining) { stop = true; break; }
                            uint32_t tok = 0;
                            bool acc = false;
                            st = verify_one_row(j, tok, acc);
                            if (st != HM_ENGINE_OK) return st;
                            emitted_tokens.push_back(tok);
                            if (r + 1 < count) {
                                if (acc) {
                                    if (spec_telem_on) ++decision.accepted;
                                    if (sp.eos_token_id != 0 && tok == sp.eos_token_id) {
                                        stop = true;
                                        break;
                                    }
                                    continue;
                                }
                                if (spec_telem_on) decision.rejected = true;
                                stop = true;
                                break;
                            }
                        }
                    }
                    r0 += g;
                }
            }
            }
            uint32_t valid_rows = prefill ? count : spec_valid_rows(count, uint32_t(emitted_tokens.size()));
            auto stream0 = static_cast<hipStream_t>(e.stream);
            if (valid_rows < count) {
                step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                                       e.stream);
                spec_telem::HostPhase rollback_phase(e.spec_telemetry,
                                                     spec_telem::Phase::Rollback);
                const uint32_t p0 = run.p0;
                /* Transactional rollback: restore only state past valid_rows. */
                ops::window_restore_span(e.window_ring + size_t(s->slot) * kSpecSnapWinBytes,
                                         e.spec_snap, p0, valid_rows, count - valid_rows,
                                         run.row0);
                if (hipMemcpyAsync(e.comp_state + size_t(s->slot) * 3 * 4 * kKVDim,
                                   e.spec_snap + kJournalBytes + run.slot_index*kSpecSnapCompBytes,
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
                if (snap.pages->rollback(s->pages, e, valid_rows)) {
                    for (unsigned p = (p0+valid_rows-1)/kWindow+1; p <= snap.pages->last; ++p)
                        ops::store_u32(e.page_table_dev + size_t(s->slot)*kPageTableStride+p,
                                       s->pages[p]);
                }
                if (e.eng_reader[0] && e.eng_reader[1] && e.engram_token_map) {
                    if (valid_rows > kMaxRows) return HM_ENGINE_E_PROTOCOL;
                    std::array<uint32_t, kMaxRows> rb_tok;
                    std::array<uint8_t, kMaxRows> rb_valid;
                    for (uint32_t r = 0; r < valid_rows; ++r) {
                        const auto &row = plan.rows[run.row0 + r];
                        rb_tok[r] = row.token_id;
                        rb_valid[r] = row.kind == 0 ? 1 : 0;
                    }
                    eng_hist_rollback(s->eng_hist, snap.hist, rb_tok.data(), rb_valid.data(),
                                      valid_rows, e.engram_token_map);
                }
                else
                    std::memcpy(s->eng_hist, snap.hist, sizeof(snap.hist));
            }
            if (!prefill && e.w.has_ext_draft()) {
                step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                                       e.stream);
                if (e.w.dspine2 && e.dspine2_batch_save) {
                    if (pending_dspine2_save_count >= HM_STEP_MAX_SLOTS) return HM_ENGINE_E_CAPACITY;
                    pending_dspine2_saves[pending_dspine2_save_count++] = {s, run.row0, valid_rows};
                } else {
                    st = e.w.dspine2 ? dspine2_save_predecessor(e, *s, run.row0, valid_rows)
                                     : save_predecessor(e, *s, run.row0, valid_rows);
                    if (st != HM_ENGINE_OK) return st;
                }
            } else if (!multi && !e.w.has_ext_draft() && spec_any) {
                step_profile::StageScope draft_prof(step_prof(e), step_profile::Stage::Draft,
                                                    e.stream);
                st = mtp_seed(e, valid_rows, row_seqslot, run.row0);
                if (st != HM_ENGINE_OK) return st;
            }
            if (!prefill) s->observe(count,valid_rows);
            s->processed += valid_rows;
            auto dec_trace = [&](uint32_t row, uint32_t tok, uint32_t i) {
                const uint16_t acc = uint16_t(prefill ? 0u
                    : std::min<uint32_t>(i, count > 0u ? count - 1u : 0u));
                uint16_t fl = uint16_t(dec_cap::kSmpExplicit |
                                       (prefill ? uint16_t(dec_cap::kSmpPrefill) : 0u));
                const bool draft_row = !prefill && count > 1u && i + 1u < count;
                const bool draft_match = draft_row && tok == drafts[i];
                if (prefill) {
                    if (greedy)
                        return dec_cap::trace_greedy(row, tok, dec_cap::kPathGreedyPick, fl, acc);
                    return dec_cap::trace_sample_row(row, tok, sp.seed, sp.top_k, sp.top_p,
                                                     plan.step_id, s->seq_id, s->emitted,
                                                     e.cfg.rank, 0u, fl, acc);
                }
                if (greedy) {
                    const uint8_t path = count == 1u
                        ? dec_cap::kPathGreedyPick
                        : (i + 1u >= count ? dec_cap::kPathGreedyBonus
                                           : (draft_match ? dec_cap::kPathGreedyAccept
                                                          : dec_cap::kPathGreedyCorrect));
                    if (draft_row && !draft_match) fl |= dec_cap::kSmpRejected;
                    return dec_cap::trace_greedy(row, tok, path, fl, acc);
                }
                if (dec_sharded) return dec_cap::trace_sample_sharded(row, tok, fl, acc);
                if (count == 1u)
                    return dec_cap::trace_sample_row(row, tok, sp.seed, sp.top_k, sp.top_p,
                                                     plan.step_id, s->seq_id, s->emitted,
                                                     e.cfg.rank, 0u, fl, acc);
                if (vmode == SpecVerifyMode::OneHot) {
                    const uint8_t path = i + 1u >= count ? dec_cap::kPathSampleBonus
                                         : (draft_match ? dec_cap::kPathSampleAccept
                                                        : dec_cap::kPathSampleCorrect);
                    if (draft_row && !draft_match) fl |= dec_cap::kSmpRejected;
                    return dec_cap::trace_sample_row(row, tok, sp.seed, sp.top_k, sp.top_p,
                                                     plan.step_id, s->seq_id, s->emitted,
                                                     e.cfg.rank, path, fl, acc);
                }
                const bool bonus = i + 1u >= count;
                const uint8_t path = bonus ? dec_cap::kPathSampleBonus
                                    : (draft_match ? dec_cap::kPathSampleAccept
                                                   : dec_cap::kPathSampleResidual);
                const uint8_t draws = path == dec_cap::kPathSampleResidual ? 2u : 1u;
                if (draft_row && !draft_match) fl |= dec_cap::kSmpRejected;
                return dec_cap::trace_spec_draw(row, tok, sp.seed, plan.step_id, s->seq_id,
                                                s->emitted, path, draws, fl, acc);
            };
            {
                step_profile::StageScope emit_prof(step_prof(e), step_profile::Stage::Sampling,
                                                   e.stream);
                uint32_t telemetry_slot = 0;
                if (spec_telem_on) {
                    telemetry_slot = s->slot >= 0 && uint32_t(s->slot) < spec_telem::kMaxSlots
                                         ? uint32_t(s->slot)
                                         : std::numeric_limits<uint32_t>::max();
                    observed.arm(telemetry_slot, s->alloc_gen, prefill);
                }
                if (!prefill && spec_telem_on) {
                    const uint32_t acc0 = sink.delivered_accepted;
                    const uint32_t ref0 = sink.delivered_refused;
                    const uint32_t sup0 = sink.delivered_suppressed;
                    const uint32_t una0 = sink.delivered_unattempted;
                    uint32_t committed = 0;
                    for (uint32_t tok_id : emitted_tokens) {
                        const uint32_t row = prefill ? run.row0 + count - 1u
                                                     : run.row0 + std::min(committed, count - 1u);
                        const dec_cap::SampleTrace tr =
                            dec_capture_on ? dec_trace(row, tok_id, committed)
                                           : dec_cap::SampleTrace{};
                        note_decision(*s, run.slot_index, row, tok_id, uint8_t(committed),
                                      dec_capture_on ? &tr : nullptr);
                        sink.emit(*s, run.slot_index, tok_id);
                        ++committed;
                        if (s->finished) break;
                    }
                    const uint32_t proposed = count > 1u ? count - 1u : 0u;
                    const auto observation = spec_telem::observe_verify_decision(
                        proposed ? plan.spec_drafts + run.row0 : nullptr, proposed,
                        emitted_tokens.data(), committed, count, remaining, sp.eos_token_id,
                        proposed ? &decision : nullptr);
                    spec_telem::TokenDelivery delivery;
                    delivery.accepted = sink.delivered_accepted - acc0;
                    delivery.refused = sink.delivered_refused - ref0;
                    delivery.suppressed = sink.delivered_suppressed - sup0;
                    delivery.unattempted = sink.delivered_unattempted - una0;
                    if (e.spec_telemetry.complete_stream(telemetry_slot, observation,
                                                         valid_rows < count, s->alloc_gen,
                                                         &delivery))
                        observed.complete();
                    else
                        observed.publish();  // no planned record: keep the facts anyway
                } else {
                    uint32_t emitted_i = 0;
                    for (uint32_t tok_id : emitted_tokens) {
                        const uint32_t row = prefill ? run.row0 + count - 1u
                                                     : run.row0 + std::min(emitted_i, count - 1u);
                        const dec_cap::SampleTrace tr =
                            dec_capture_on ? dec_trace(row, tok_id, emitted_i)
                                           : dec_cap::SampleTrace{};
                        note_decision(*s, run.slot_index, row, tok_id, uint8_t(emitted_i),
                                      dec_capture_on ? &tr : nullptr);
                        sink.emit(*s,run.slot_index,tok_id);
                        ++emitted_i;
                        if (s->finished) break;
                    }
                    // A prefill stream has no planned decode record: its commits
                    // and callbacks go to the prefill census instead.
                    if (spec_telem_on) observed.publish();
                }
            }
            s->pending_draft_count = 0;
            s->pending_q_probs.clear();
            spec_q_release(e, *s);
            s->pending_q_deterministic = false;
            if (!prefill) {
                if (pending >= kSpecSlots || emitted_tokens.empty()) return HM_ENGINE_E_PROTOCOL;
                requests[pending++] = {s,emitted_tokens.back()};
            } else if ((sp.flags & 1u) && !s->finished && !emitted_tokens.empty() &&
                       pending < kSpecSlots) {
                requests[pending++] = {s,emitted_tokens.back()};
                ++prefill_ready;
            }
        }
        if (pending_dspine2_save_count) {
            step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                                   e.stream);
            st = dspine2_save_predecessor_batch(
                e, {pending_dspine2_saves, pending_dspine2_save_count});
            if (st != HM_ENGINE_OK) return st;
        }
        if (multi && !e.w.has_ext_draft() && spec_any) {
            step_profile::StageScope draft_prof(step_prof(e), step_profile::Stage::Draft,
                                                e.stream);
            st = mtp_seed(e,rows,row_seqslot,0,true);
            if (st != HM_ENGINE_OK) return st;
        }
        verify_phase.stop();
        // Client callback time is not verify work. Remove it from the shared
        // batch verify scope (every slot, not just the first) and publish it
        // separately as callback_ms; the phase is never divided among slots.
        cb_time.flush();
        // Drafting reuses x_norm and logits. Consume every target row first.
        return finish();
    }
    const bool batch_draft = decodes <= kSpecSlots &&
        std::all_of(plan.slots.begin(), plan.slots.end(), [&](const SlotMeta &sm) {
            return sm.kind == 1 || sm.kind == 3 ||
                   (!sm.kind && sm.token_count == 1 && (e.adaptive || (sm.sp.flags & 1u)));
        });
    for (uint32_t r = 0; r < rows; ++r) {
        if (!(plan.rows[r].flags & 2u)) continue;
        SeqState *s = e.slot_seq[row_seqslot[r]];
        if (!s) return HM_ENGINE_E_PROTOCOL;
        step_profile::StageScope sample_prof(step_prof(e), step_profile::Stage::Sampling,
                                             e.stream);
        const SampleParams &sp = s->sp;
        unsigned index = head.offset[plan.rows[r].slot_index];
        uint32_t token = 0;
        if (spec_greedy(sp)) token = picks[index];
        else {
            st = projection.sample(index,*s,s->emitted,&token);
            if (st != HM_ENGINE_OK) return st;
        }
        // The batched greedy readback already checked the stream error word
        // before any callback. Only sampled rows may have queued more work.
        if (!spec_greedy(sp)) {
            st = check_device_error(e);
            if (st != HM_ENGINE_OK) return st;
        }
        const auto &meta = plan.slots[plan.rows[r].slot_index];
        const bool track = !meta.kind && spec_telem_on;
        uint32_t telemetry_slot = 0;
        if (spec_telem_on) {
            telemetry_slot = s->slot >= 0 && uint32_t(s->slot) < spec_telem::kMaxSlots
                                 ? uint32_t(s->slot)
                                 : std::numeric_limits<uint32_t>::max();
            observed.arm(telemetry_slot, s->alloc_gen, meta.kind != 0);
        }
        const uint32_t acc0 = track ? sink.delivered_accepted : 0u;
        const uint32_t ref0 = track ? sink.delivered_refused : 0u;
        const uint32_t sup0 = track ? sink.delivered_suppressed : 0u;
        const uint32_t una0 = track ? sink.delivered_unattempted : 0u;
        if (spec_telem_on) {
            dec_cap::SampleTrace tr;
            if (dec_capture_on) {
                uint16_t fl = uint16_t(dec_cap::kSmpExplicit |
                                       (meta.kind == 1 ? uint16_t(dec_cap::kSmpPrefill) : 0u));
                if (spec_greedy(sp))
                    tr = dec_cap::trace_greedy(r, token, dec_cap::kPathGreedyPick, fl);
                else
                    tr = dec_cap::trace_sample_row(r, token, sp.seed, sp.top_k, sp.top_p,
                                                   plan.step_id, s->seq_id, s->emitted,
                                                   e.cfg.rank, 0u, fl);
            }
            note_decision(*s, plan.rows[r].slot_index, r, token, 0u,
                          dec_capture_on ? &tr : nullptr);
        }
        sink.emit(*s,plan.rows[r].slot_index,token);
        if (track) {
            spec_telem::TokenDelivery delivery;
            delivery.accepted = sink.delivered_accepted - acc0;
            delivery.refused = sink.delivered_refused - ref0;
            delivery.suppressed = sink.delivered_suppressed - sup0;
            delivery.unattempted = sink.delivered_unattempted - una0;
            if (e.spec_telemetry.complete_plain(telemetry_slot, 1u, false, s->alloc_gen,
                                                &delivery))
                observed.complete();
            else
                observed.publish();  // no planned record: keep the facts anyway
        } else if (spec_telem_on) {
            // A prefill row has no planned decode record: its commit and its
            // callback go to the prefill census instead.
            observed.publish();
        }
        if (!meta.kind) s->observe(1, 1);
        if (!plan.spec_replay && batch_draft && (sp.flags & 1u) && !s->finished &&
            (meta.kind == 0 || meta.kind == 1)) {
            if (meta.kind == 0) {
                if (pending >= kSpecSlots) return HM_ENGINE_E_PROTOCOL;
                requests[pending++] = {s,token};
            } else if (pending < kSpecSlots) {
                requests[pending++] = {s,token};
                ++prefill_ready;
            }
        }
    }
    for (const auto &run : runs) e.slot_seq[run.seqslot]->processed += run.count;
    if (e.w.dspine2 && !dspine2_pre_save) {
        step_profile::StageScope rollback_prof(step_prof(e), step_profile::Stage::Rollback,
                                               e.stream);
        // Keep aux_hidden_fusion + Hybrid Own-SWA completely off the Token-0 TTFT path,
        // including for prefix-cached prefills.
        if (e.dspine2_batch_save) {
            Dspine2SaveRequest saves[HM_STEP_MAX_SLOTS];
            size_t save_count = 0;
            for (const auto &run : runs) {
                for (auto frame : yoco.spans(kLayers - 1, run.row0, run.count)) {
                    if (frame.kv_only) continue;
                    if (save_count >= HM_STEP_MAX_SLOTS) return HM_ENGINE_E_CAPACITY;
                    saves[save_count++] = {e.slot_seq[run.seqslot], frame.first, frame.count};
                }
            }
            if (save_count) {
                st = dspine2_save_predecessor_batch(e, {saves, save_count});
                if (st != HM_ENGINE_OK) return st;
            }
        } else {
            for (const auto &run : runs) {
                for (auto frame : yoco.spans(kLayers - 1, run.row0, run.count)) {
                    if (frame.kv_only) continue;
                    st = dspine2_save_predecessor(e, *e.slot_seq[run.seqslot], frame.first, frame.count);
                    if (st != HM_ENGINE_OK) return st;
                }
            }
        }
        if (cache_prefill) {
            for (const auto &run : runs) {
                auto &seq = *e.slot_seq[run.seqslot];
                for (auto [end, id] : seq.captures) {
                    if (yoco.active()) {
                        auto live = yoco.spans(kLayers - 1, end - run.p0 - 1, 1);
                        if (live.size() != 1 || live.begin()->kv_only) return HM_ENGINE_E_PROTOCOL;
                    }
                    st = capture_prefix(e, seq, id, run.row0 + end - run.p0 - 1);
                    if (st != HM_ENGINE_OK) return st;
                }
                seq.captures.size = 0;
                if (run.p0 + run.count >= seq.prefix_end) {
                    seq.cuts = {};
                    seq.prefix_end = 0;
                }
            }
        }
    }
    return finish();
}

} // namespace hmrt
