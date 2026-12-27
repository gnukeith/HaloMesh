#include "runtime_internal.hpp"
#include "snapshot.hpp"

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

static constexpr uint32_t kPlanMagic = 0x484D5035u;
static constexpr uint32_t kCmdReady = 0x484D5244u;
static constexpr uint32_t kCmdHeartbeat = 0x484D4842u;
static constexpr uint32_t kCmdStep = 0x484D5354u;
static constexpr uint32_t kCmdVisionSlice = 0x484D5653u;
static constexpr uint32_t kCmdVisionCancel = 0x484D5643u;
static constexpr uint32_t kCmdPurge = 0x484D5055u;
static constexpr uint32_t kCmdShutdown = 0x484D5344u;
static constexpr uint64_t kCmdTimeoutNs = 5000000000ULL; /* 5 s liveness timeout */

static hm_engine_status_t exchange_cmd(Engine &e, uint32_t cmd, uint32_t arg1, uint32_t arg2,
                                       uint32_t *out_cmd, uint32_t *out_arg1, uint32_t *out_arg2,
                                       bool idle_worker = false) {
    hm_rdma_inline_exchange_t ex{};
    uint32_t words[3] = {cmd, arg1, arg2};
    ex.length = sizeof(words);
    std::memcpy(ex.local, words, sizeof(words));
    hm_engine_status_t st =
        (idle_worker && e.cfg.rank != 0)
            ? exchange_idle_worker(e, ex, kCmdTimeoutNs, kCmdStep)
            : exchange_inline(e, ex, kCmdTimeoutNs);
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

// Weights are gathered on rank zero. Workers agree on the layer boundary
// before returning to the ordinary heartbeat/step/purge loop.
static hm_engine_status_t vision_ack(Engine &e, uint32_t cmd, unsigned layer, unsigned count) {
    hm_rdma_inline_exchange_t ex{};
    uint32_t words[] = {cmd,layer,count};
    ex.length = sizeof(words);
    std::memcpy(ex.local,words,sizeof(words));
    auto st = exchange_inline(e,ex,kCmdTimeoutNs);
    if (st != HM_ENGINE_OK) return st;
    for (auto &peer : ex.peer)
        if (std::memcmp(peer,words,sizeof(words))) return HM_ENGINE_E_PROTOCOL;
    return HM_ENGINE_OK;
}

static hm_engine_status_t vision_command(Engine &e, uint32_t cmd, unsigned layer, unsigned count) {
    std::lock_guard lock(e.fabric_mu);
    if (e.fabric_fatal) return HM_ENGINE_E_RDMA;
    auto st = exchange_cmd(e,cmd,layer,count,nullptr,nullptr,nullptr);
    if (st == HM_ENGINE_OK) st = vision_ack(e,cmd,layer,count);
    if (st != HM_ENGINE_OK) e.fabric_fatal = true;
    return st;
}

hm_engine_status_t dispatch_vision_slice(Engine &e, unsigned layer) {
    return vision_command(e,kCmdVisionSlice,layer,1);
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
        if (instance) report_cleanup(hipGraphExecDestroy(instance));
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
    if (exec) report_cleanup(hipGraphExecDestroy(static_cast<hipGraphExec_t>(exec)));
    exec = tx = nullptr;
}

void report_cleanup(int status) {
    if (status != hipSuccess)
        std::fprintf(stderr,"halomesh_runtime: HIP cleanup failed: %s\n",
                     hipGetErrorString(static_cast<hipError_t>(status)));
}

// Scope zero is teardown. Scrub the entire allocation, including unused slot
// tails and uninstalled rows left by interrupted copies, before freeing it.
static hipError_t scrub_vision(Engine &e, uint64_t scope, bool keep_cache = false) {
    auto stream = static_cast<hipStream_t>(e.stream);
    auto &cache = e.vision_cache;
    e.vision_stage = {};
    if (!keep_cache) ++cache.epoch;
    hipError_t result = hipSuccess;
    bool queued = false;
    auto zero = [&](void *ptr, size_t bytes) {
        if (!ptr || !bytes) return;
        queued = true;
        auto st = hipMemsetAsync(ptr, 0, bytes, stream);
        if (st != hipSuccess) result = st;
    };
    for (unsigned i = 0; !keep_cache && i < cache.capacity; ++i) {
        auto &entry = cache.entries[i];
        if (scope && entry.scope_hash != scope) continue;
        if (cache.data) zero(cache.rows(&entry), kVisionSlotBytes);
        entry = {};
    }
    zero(e.vision_scratch, e.vision_scratch_bytes);
    zero(e.img_embed, size_t(kMaxRows)*kHidden*sizeof(uint16_t));
    if (queued || e.vision_upload || e.gather_buf) {
        auto st = hipStreamSynchronize(stream);
        // A failed fence cannot prove that DMA has stopped reading the host buffers.
        if (st != hipSuccess) return st;
    }
    if (e.vision_upload) explicit_bzero(e.vision_upload, kVisionUploadBytes);
    if (e.gather_buf) explicit_bzero(e.gather_buf, kGatherBytes);
    return result;
}

static bool wait_stream_quiesce(void *stream, std::chrono::steady_clock::time_point deadline) {
    if (!stream) return true;
    auto s = static_cast<hipStream_t>(stream);
    for (;;) {
        hipError_t st = hipStreamQuery(s);
        if (st == hipSuccess) return true;
        if (st != hipErrorNotReady) return false;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

static void poison_fatal_signals(Engine &e) {
    if (e.signals) {
        __atomic_store_n(&e.signals[0].done, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
        __atomic_store_n(&e.signals[1].done, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
    }
    if (e.cp) {
        e.cp->aborted.store(true, std::memory_order_release);
        for (auto &c : e.cp->calls) {
            if (c.acquired) __atomic_store_n(c.acquired, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
            if (c.done) __atomic_store_n(c.done, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
        }
    }
}

void workspace_free(Engine &e) {
    if (e.fabric_fatal.load(std::memory_order_acquire)) {
        poison_fatal_signals(e);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        const bool a_idle = wait_stream_quiesce(e.stream, deadline);
        const bool b_idle = !e.lane_b || wait_stream_quiesce(e.lane_b->stream, deadline);
        if (!a_idle || !b_idle) {
            // A wedged GPU queue would block hipStreamSynchronize, hipFree, or thread
            // joins (snapshots, compute_lane, prefetch, worker) forever and prevent
            // systemd from restarting the rank. Skip all blocking teardown and let
            // process exit trigger kernel KFD queue eviction and full memory reclaim.
            std::fprintf(stderr,
                         "halomesh_runtime: GPU stream did not quiesce after fatal error "
                         "(lane_a=%d lane_b=%d); skipping blocking teardown\n",
                         int(a_idle), int(b_idle));
            std::fflush(stderr);
            e.wedged_teardown = true;
            if (e.worker.thread.joinable()) {
                e.worker.thread.detach();
            }
            return;
        }
    }
    e.snapshots.reset();
    e.snapshot_files.reset();
    e.compute_lane.stop();
    stop_prefill_worker(e);
    if (e.stream) report_cleanup(hipStreamSynchronize(static_cast<hipStream_t>(e.stream)));
    if (e.lane_b && e.lane_b->stream) {
        auto stream = static_cast<hipStream_t>(e.lane_b->stream);
        report_cleanup(hipStreamSynchronize(stream));
        report_cleanup(hipStreamDestroy(stream));
    }
    e.lane_b.reset();
    const auto scrub = scrub_vision(e, 0);
    report_cleanup(scrub);
    // A failed wipe must not return tenant data to a reusable device pool.
    if (scrub != hipSuccess) {
        if (e.img_embed) e.ws = nullptr;
        e.vision_cache.data = nullptr;
        e.vision_scratch = nullptr;
        e.vision_upload = nullptr;
        e.gather_buf = nullptr;
    }
    e.img_embed = nullptr;
    e.vision_scratch_bytes = 0;
    e.pending_images.clear();
    auto drop_event = [](void *&event) {
        if (event) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(event)));
        event = nullptr;
    };
    for (auto &event : e.cache_evt) drop_event(event);
    drop_event(e.split_start);
    drop_event(e.split_done);
    if (e.signals) { report_cleanup(hipHostFree(e.signals)); e.signals = nullptr; }
    if (e.gather_buf) { report_cleanup(hipHostFree(e.gather_buf)); e.gather_buf = nullptr; }
    e.prefetch.stop();
    e.cp.reset();
    for (auto &graph : e.graphs) graph.reset();
    e.graphs.clear();
    std::fill_n(e.warmed,std::size(kDecodeRows),false);
    e.decode = nullptr;
    if (e.produced) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.produced)));
    if (e.consumed) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.consumed)));
    e.produced = e.consumed = nullptr;
    if (!e.seqs.empty()) {
        std::vector<SeqState *> all;
        for (auto &kv : e.seqs) all.push_back(kv.second);
        e.seqs.clear();
        for (SeqState *s : all) delete s;
    }
    if (e.experts_u2_dev) { report_cleanup(hipFree(e.experts_u2_dev)); e.experts_u2_dev = nullptr; }
    if (e.experts_dev) { report_cleanup(hipFree(e.experts_dev)); e.experts_dev = nullptr; }
    if (e.ws) { report_cleanup(hipFree(e.ws)); e.ws = nullptr; }
    e.ws_bytes = 0;
    e.dfly_global_kv = nullptr;
    e.prefix_storage = nullptr;
    e.pending_prefix.clear();
    e.baselines = {};
    for (auto &cp : e.prefixes) cp = {};
    if (e.host_gate_ids) { report_cleanup(hipHostFree(e.host_gate_ids)); e.host_gate_ids = nullptr; }
    if (e.host_gate_routes) { report_cleanup(hipHostFree(e.host_gate_routes)); e.host_gate_routes = nullptr; }
    if (e.host_job_rows) { report_cleanup(hipHostFree(e.host_job_rows)); e.host_job_rows = nullptr; }
    if (e.host_job_routes) { report_cleanup(hipHostFree(e.host_job_routes)); e.host_job_routes = nullptr; }
    if (e.gpu_sync_flag) { report_cleanup(hipHostFree(e.gpu_sync_flag)); e.gpu_sync_flag = nullptr; }
    if (e.attention_batches) { report_cleanup(hipHostFree(e.attention_batches)); e.attention_batches = nullptr; }
    if (e.arg_host_buf) { report_cleanup(hipHostFree(e.arg_host_buf)); e.arg_host_buf = nullptr; }
    if (e.kv_pages) { report_cleanup(hipFree(e.kv_pages)); e.kv_pages = nullptr; }
    if (e.vision_upload) {
        report_cleanup(hipHostFree(e.vision_upload));
        e.vision_upload = nullptr;
    }
    if (e.vision_cache.data) report_cleanup(hipFree(e.vision_cache.data));
    e.vision_cache = {};
    if (e.vision_scratch) { report_cleanup(hipFree(e.vision_scratch)); e.vision_scratch = nullptr; }
    if (e.device_error_mapped) {
        if (e.device_error_host) report_cleanup(hipHostFree(e.device_error_host));
        e.device_error_host = nullptr;
        e.device_error = nullptr;
        e.device_error_mapped = false;
    } else if (e.device_error) {
        report_cleanup(hipFree(e.device_error));
        e.device_error = nullptr;
    }
    if (e.stream) { report_cleanup(hipStreamDestroy(static_cast<hipStream_t>(e.stream))); e.stream = nullptr; }
    if (e.engram_token_map) { delete[] e.engram_token_map; e.engram_token_map = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (e.eng_tier1[i]) { hm_engram_cache_destroy(e.eng_tier1[i]); e.eng_tier1[i] = nullptr; }
        if (e.eng_tier0[i]) { hm_engram_tier0_destroy(e.eng_tier0[i]); e.eng_tier0[i] = nullptr; }
        if (e.eng_reader[i]) { hm_engram_reader_close(e.eng_reader[i]); e.eng_reader[i] = nullptr; }
    }
    if (e.w.vision_full_dev) { report_cleanup(hipFree(e.w.vision_full_dev)); e.w.vision_full_dev = nullptr; }
    if (e.w.patch_w_padded) { report_cleanup(hipFree(e.w.patch_w_padded)); e.w.patch_w_padded = nullptr; }
    if (e.w.image_start_full) {
        report_cleanup(hipFree(const_cast<uint16_t *>(e.w.image_start_full)));
        e.w.image_start_full = e.w.image_end_full = e.w.image_newline_full = nullptr;
    }
    ModelWeights &w = e.w;
    if (w.arena_host) {
        if (w.arena_host_malloc) report_cleanup(hipHostFree(w.arena_host));
        else {
            if (w.arena_registered) report_cleanup(hipHostUnregister(w.arena_host));
            munmap(w.arena_host, w.arena_bytes);
        }
        w.arena_host = nullptr;
    }
    if (w.side_host) {
        if (w.side_host_malloc) report_cleanup(hipHostFree(w.side_host));
        else {
            if (w.side_registered) report_cleanup(hipHostUnregister(w.side_host));
            munmap(w.side_host, w.side_bytes);
        }
        w.side_host = nullptr;
    }
    release_vision_shard(w);
    w.dfly_arena.release();
    w.dfly_side.release();
    w.dfly.reset();
    w.layers.clear();
    w.tensors.clear();
    w.vision_blocks.clear();
}

static void *coherent_alloc(size_t bytes, void *);

static hm_engine_status_t init_lanes(Engine &e) {
    e.gather_buf = static_cast<uint8_t *>(coherent_alloc(kGatherBytes*(1+unsigned(e.pingpong)),nullptr));
    if (!e.gather_buf) return HM_ENGINE_E_HIP;
    if (!e.pingpong) return HM_ENGINE_OK;
    auto &b = *(e.lane_b = std::make_unique<Engine>());
    b.owner = &e;
    b.cfg = e.cfg;
    b.device_error = e.device_error;
    b.moe_coop_blocks = e.moe_coop_blocks;
    b.pair_qkv = e.pair_qkv;
    b.kv_unpack_reuse = e.kv_unpack_reuse;
    b.tier1_fusions = e.tier1_fusions;
    b.grouped_min = e.grouped_min;
    b.gather_buf = e.gather_buf+kGatherBytes;
    b.slot_seq.resize(kMaxSeqSlots);
    hipStream_t stream;
    if (hipStreamCreateWithFlags(&stream,hipStreamNonBlocking) != hipSuccess) return HM_ENGINE_E_HIP;
    b.stream = stream;
    auto create = [](void *&p) {
        hipEvent_t event;
        if (hipEventCreateWithFlags(&event,hipEventDisableTiming) != hipSuccess) return false;
        p = event;
        return true;
    };
    if (!create(e.split_start) || !create(e.split_done)) return HM_ENGINE_E_HIP;
    for (auto &event : e.cache_evt)
        if (!create(event)) return HM_ENGINE_E_HIP;
    static_assert(2*sizeof(PipeSignals) <= 4096);
    e.signals = static_cast<PipeSignals *>(coherent_alloc(4096,nullptr));
    if (!e.signals) return HM_ENGINE_E_HIP;
    std::memset(e.signals,0,4096);
    b.signals = e.signals+1;
    int device;
    if (hipGetDevice(&device) != hipSuccess) return HM_ENGINE_E_HIP;
    return e.compute_lane.start([device]() noexcept {
        return hipSetDevice(device) == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    });
}

hm_engine_status_t workspace_init(Engine &e) {
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream,hipStreamNonBlocking) != hipSuccess) return HM_ENGINE_E_HIP;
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
    std::vector<hm_expert_u2> flat_u2;
    auto append = [&](const auto &layer, unsigned count) {
        if (layer.experts.size() != count) return false;
        if (!layer.experts_u2.empty() && layer.experts_u2.size() != layer.experts_count)
            return false;
        flat_ex.insert(flat_ex.end(), layer.experts.begin(), layer.experts.end());
        flat_u2.insert(flat_u2.end(),layer.experts_u2.begin(),layer.experts_u2.end());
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
    if (!flat_u2.empty()) {
        size_t bytes = flat_u2.size()*sizeof(hm_expert_u2);
        if (hipMalloc(&e.experts_u2_dev,bytes) != hipSuccess ||
            hipMemcpy(e.experts_u2_dev,flat_u2.data(),bytes,hipMemcpyHostToDevice) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    auto *u2 = e.experts_u2_dev;
    auto *expert = e.experts_dev;
    for (auto &layer : e.w.layers) {
        if (!layer.experts_u2.empty()) {
            layer.experts_u2_dev = u2;
            u2 += layer.experts_u2.size();
        }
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
    auto status = init_lanes(e);
    if (status != HM_ENGINE_OK) return status;
    const auto bytes = workspace_layout(e);
    if (!bytes.arena || e.cfg.kv_pool_bytes < HM_KV_PAGE_BYTES) return HM_ENGINE_E_CAPACITY;
    if (bytes.experts != flat_ex.size()*sizeof(hm_expert)+flat_u2.size()*sizeof(hm_expert_u2))
        return HM_ENGINE_E_PROTOCOL;
    if (hipMalloc(&e.ws,bytes.arena) != hipSuccess) return HM_ENGINE_E_HIP;
    e.ws_bytes = bytes.arena;
    workspace_layout(e);
    const size_t rows = kMaxRows;
    const size_t stage_elems = size_t(kMaxRows) * kTopK;
    if (hipHostMalloc(reinterpret_cast<void **>(&e.host_gate_ids), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.host_gate_routes), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.host_job_rows), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.host_job_routes), stage_elems * 4u,
                      hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.attention_batches), 2*kLayers*sizeof(AttentionBatch),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&e.arg_host_buf), kMaxRows * 2 * sizeof(uint32_t),
                      hipHostMallocCoherent) != hipSuccess)
        return HM_ENGINE_E_HIP;
    e.plan.rows.reserve(kMaxRows);
    e.plan.slots.reserve(HM_STEP_MAX_SLOTS);
    e.plan_words_buf.reserve(kMaxPlanWords);
    e.emitted_buf.reserve(kSpecMaxRows);
    e.p_raw_buf.resize(kVocab);
    e.p_probs_buf.reserve(kVocab);
    e.residual_buf.resize(kVocab);
    // The initial selector is invariant. Reuse pinned route staging before the first forward.
    static_assert(kTopK >= 4);
    for (unsigned i = 0; i < rows*4; ++i) e.host_gate_routes[i] = i%4 == 0 ? 1.f : 0.f;
    if (hipMemcpyAsync(e.pre_mix,e.host_gate_routes,rows*4*sizeof(float),hipMemcpyHostToDevice,stream)
        != hipSuccess) return HM_ENGINE_E_HIP;
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    if (hipMalloc(&e.kv_pages,bytes.pages) != hipSuccess) return HM_ENGINE_E_HIP;
    if (e.lane_b) {
        e.lane_b->kv_pages = e.kv_pages;
        if (hipMemsetAsync(e.lane_b->hc_counters,0,256,stream) != hipSuccess) return HM_ENGINE_E_HIP;
    }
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
    auto state = std::make_unique<SeqState>();
    SeqState *s = state.get();
    s->seq_id = seq_id;
    s->slot = slot;
    if (e.w.dfly) {
        s->dfly_prev_x_norm = e.dfly_hidden + slot * kHidden;
        s->dfly_prev_topk = e.dfly_picks + slot * 3 * kIndexTopK;
    }
    s->active = true;
    s->pages.assign(kPageTableStride, UINT32_MAX);
    s->eng_hist[0] = s->eng_hist[1] = s->eng_hist[2] = -1;
    auto stream = static_cast<hipStream_t>(e.stream);
    /* Async-zero page table on engine stream to avoid global default-stream stall on arrivals. */
    if (hipMemsetAsync(static_cast<void *>(e.page_table_dev + size_t(slot) * kPageTableStride), 0xFF,
              size_t(kPageTableStride) * 4, stream) != hipSuccess) return nullptr;
    /* Compressor state: kv 0, gate -inf. Precomputed static template avoids per-arrival heap alloc. */
    static const auto kCompInit = [] {
        std::array<float, 3 * 4 * kKVDim> a{};
        for (int cidx = 0; cidx < 3; ++cidx)
            for (int j = 0; j < 2 * kKVDim; ++j)
                a[(cidx * 4 + 2) * kKVDim + j] = -INFINITY;
        return a;
    }();
    if (hipMemcpyAsync(e.comp_state + size_t(slot) * 3 * 4 * kKVDim, kCompInit.data(),
              kCompInit.size() * sizeof(float), hipMemcpyHostToDevice, stream) != hipSuccess)
        return nullptr;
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
    e.seqs.emplace(seq_id, s);
    e.slot_seq[slot] = s;
    return state.release();
}

void seq_reset(Engine &e, SeqState &s) {
    spec_q_release(e, s);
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

EngramPolicy engram_policy(const ModelWeights &w, unsigned rank, uint64_t budget) {
    EngramPolicy policy;
    if (budget <= kEngramReserve) return policy;
    budget -= kEngramReserve;
    // Pin a complete, contiguous Layer-1 family, in preference order. Partial
    // prefixes disproportionately serve a single column and displace Tier-1.
    for (unsigned family : {1u,2u,0u}) {
        uint64_t first = 0, rows = 0;
        bool contiguous = true;
        for (unsigned i = 0; i < 8; ++i) {
            unsigned col = w.engram_cols[0][i];
            if (col/HM_ENGRAM_N_HEADS != family) continue;
            if (!rows) first = w.engram_col_starts[0][i];
            if (first+rows != w.engram_col_starts[0][i]) contiguous = false;
            rows += hm_engram_bucket_prime(0,col);
        }
        if (!rows || !contiguous || rows > budget/HM_ENGRAM_ROW_SLOT_BYTES) continue;
        policy.pin = {0,rank,family,first,rows};
        budget -= rows*HM_ENGRAM_ROW_SLOT_BYTES;
        break;
    }
    policy.tier1_rows = uint32_t(std::min<uint64_t>(budget/2/kTier1BytesPerRow,10000000));
    if (policy.tier1_rows < 2) policy.tier1_rows = 0;
    return policy;
}

static hm_engine_status_t setup_engram(Engine &e, const hm_runtime_fabric_config_t &cfg) {
    if (!cfg.engram_token_map_path || !cfg.engram_layer1_path || !cfg.engram_layer14_path)
        return HM_ENGINE_E_INVALID;
    if (!e.w.engram_cols_loaded[0] || !e.w.engram_cols_loaded[1]) return HM_ENGINE_E_LOAD;
    hm_engine_status_t st = load_token_map(e, cfg.engram_token_map_path);
    if (st != HM_ENGINE_OK) return st;
    const char *paths[2] = {cfg.engram_layer1_path, cfg.engram_layer14_path};
    EngramSizes bytes{};
    for (unsigned li = 0; li < 2; ++li) {
        struct stat sb{};
        if (stat(paths[li],&sb) || !S_ISREG(sb.st_mode) || sb.st_size <= 0) return HM_ENGINE_E_LOAD;
        bytes[li] = sb.st_size;
    }
    if (!resolve_engram_files(e.w,bytes)) {
        std::fprintf(stderr,"halomesh_runtime: Engram column layout mismatch (%llu, %llu bytes)\n",
                     static_cast<unsigned long long>(bytes[0]),static_cast<unsigned long long>(bytes[1]));
        return HM_ENGINE_E_LOAD;
    }
    e.engram_hot_bytes = std::max(cfg.engram_hot_bytes,e.cfg.hot_cache_bytes);
    const auto policy = engram_policy(e.w,e.cfg.rank,e.engram_hot_bytes);
    for (int li = 0; li < 2; ++li) {
        hm_transport_status_t tst = hm_engram_reader_open(paths[li], 64, &e.eng_reader[li]);
        if (tst != HM_TRANSPORT_OK) {
            std::fprintf(stderr, "halomesh_runtime: engram[%d] reader_open failed: %d\n", li,
                         int(tst));
            return HM_ENGINE_E_LOAD;
        }
        if (hm_engram_reader_ring_flags(e.eng_reader[li],&e.reader_flags[li]) != HM_TRANSPORT_OK)
            return HM_ENGINE_E_LOAD;
        if (!li && policy.pin.row_count) {
            auto tc = policy.pin;
            tst = hm_engram_tier0_create(&tc, &e.eng_tier0[li]);
            if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_CAPACITY;
            tst = hm_engram_tier0_load(e.eng_tier0[li], paths[li], 60000000000ULL);
            if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_LOAD;
        }
        if (policy.tier1_rows) {
            hm_engram_cache_config_t cc{};
            cc.capacity_rows = policy.tier1_rows;
            cc.layer_id = uint32_t(li);
            tst = hm_engram_cache_create(&cc, &e.eng_tier1[li]);
            if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_CAPACITY;
        }
    }
    return HM_ENGINE_OK;
}

bool runtime_options(Engine &e) {
    auto number = [](const char *name, auto &x, uint32_t lo, uint32_t hi) {
        const char *v = std::getenv(name);
        if (!v) return true;
        const char *end = v + std::strlen(v);
        auto r = std::from_chars(v, end, x);
        return r.ec == std::errc{} && r.ptr == end && x >= lo && x <= hi;
    };
    uint32_t zero = 1, ping = 1, full = 0, graphs = 1, adaptive = 1, spin = 1;
    uint32_t yoco = 1, pair = 1, cp = 0, tier1 = 0;
    if (!number("HALOMESH_PREFIX_PRELOAD_MAX_FILES",e.preload_files,0,kPrefixSlots) ||
        !number("HALOMESH_VISION_WMMA_ATTN",e.vision_wmma,0,1) ||
        !number("HALOMESH_VISION_SLICE_LAYERS",e.vision_slice,0,32) ||
        !number("HALOMESH_VISION_CACHE_SLOTS",e.vision_cache.capacity,0,64) ||
        !number("HALOMESH_KV_UNPACK_REUSE", e.kv_unpack_reuse, 0, 1) ||
        !number("HALOMESH_YOCO_SKIP", yoco, 0, 1) ||
        !number("HALOMESH_V16_PAIR_QKV", pair, 0, 1) ||
        !number("HALOMESH_CP_GRAPH", cp, 0, 1) ||
        !number("HALOMESH_TIER1_FUSIONS", tier1, 0, 1) ||
        !number("HALOMESH_RDMA_ZEROCOPY", zero, 0, 1) ||
        !number("HALOMESH_GPU_SPIN_SYNC", spin, 0, 1) ||
        !number("HALOMESH_HIP_GRAPHS", graphs, 0, 1) ||
        !number("HALOMESH_BATCH_SPEC_ADAPTIVE", adaptive, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG", ping, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG_MIN", e.pingpong_min, 1, kMaxRows) ||
        !number("HALOMESH_MOE_GROUPED_MIN_M", e.grouped_min, 17, kMoeGroupedMaxRows) ||
        !number("HALOMESH_DSPARK_K", e.dspark_k, 1, kMtpBlock) ||
        !number("HALOMESH_SPEC_MAX_ACTIVE", e.spec_max_active, 1, kSpecSlots) ||
        !number("HALOMESH_SPEC_MULTI_K", e.spec_multi_k, 0, kMtpBlock) ||
        !number("HALOMESH_SUFFIX_MAX_K", e.suffix_limit, 0, kSpecMaxDrafts) ||
        !number("HALOMESH_SUFFIX_MIN_MATCH", e.suffix_min, 4, 12) ||
        !number("HALOMESH_DFLY_KV_PAGES", e.dfly_kv_page_cap, 0, HM_KV_PAGE_SLOTS) ||
        !number("HALOMESH_DFLY_SHORTLIST_K", e.shortlist, 0, kVocab) ||
        !number("HALOMESH_DFLY_FULL_HEAD", full, 0, 1)) return false;
    if (const char *value = std::getenv("HALOMESH_PREFIX_PRELOAD_MAX_BYTES")) {
        auto *end = value+std::strlen(value);
        auto r = std::from_chars(value,end,e.preload_bytes);
        if (r.ec != std::errc{} || r.ptr != end) return false;
    }
    if (const char *value = std::getenv("HALOMESH_PREFIX_YOCO_BUDGET")) {
        const auto *end = value+std::strlen(value);
        auto r = std::from_chars(value,end,e.prefix_budget);
        if (r.ec != std::errc{} || r.ptr != end || !(e.prefix_budget >= 0 && e.prefix_budget <= 1))
            return false;
    }
    if (tier1 && (!HM_TIER1_EAGER_FUSIONS || cp)) return false;
    e.yoco_skip = yoco;
    e.pair_qkv = pair;
    e.cp_graph = cp;
    e.tier1_fusions = tier1;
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
    }, [](void *p) { report_cleanup(hipHostFree(p)); });
}
static void coherent_free(void *ptr, size_t, void *) { report_cleanup(hipHostFree(ptr)); }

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
    e.fabric_slots = rc.slots;
    if (e.cp_graph) {
        if (!e.hip_graphs || !e.rdma_zero_copy || rc.slots < 2 || !replicated_decode(e.w))
            return HM_ENGINE_E_INVALID;
        e.cp = std::make_unique<CpProgram>();
        auto status = e.cp->init();
        if (status != HM_ENGINE_OK) return status;
    } else if (e.hip_graphs) {
        e.graphs.resize(std::size(kDecodeRows)*2*kLayers*rc.slots);
    }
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
        st = check_device_error(e);
        if (st != HM_ENGINE_OK) return st;
        release_vision_shard(e.w);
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
        for (uint32_t opt : {kPlanMagic, kCmdPurge, kCmdVisionSlice, kCmdVisionCancel,
                             unsigned(std::getenv("HALOMESH_PREFIX_SNAPSHOT_DIR") != nullptr),
                             e.preload_files, uint32_t(e.preload_bytes), uint32_t(e.preload_bytes>>32),
                             e.kv_unpack_reuse, uint32_t(e.yoco_skip), uint32_t(e.pair_qkv),
                             uint32_t(e.cp_graph), uint32_t(e.tier1_fusions), kInlinePicks, e.suffix_limit, e.suffix_min, e.dspark_k, e.spec_max_active, e.spec_multi_k, e.shortlist,
                             e.kv_page_slot_count, e.dfly_kv_page_cap, e.grouped_min, e.pingpong_min,
                             kSpecSlots, kSpecBatchRows, uint32_t(e.hip_graphs), uint32_t(e.adaptive),
                             uint32_t(e.pingpong), uint32_t(e.rdma_zero_copy), uint32_t(e.gpu_spin_sync)})
            signature = (signature ^ opt) * 16777619u;
        uint32_t hdr[5] = {kCmdReady, cfg.qps_per_peer, signature};
        for (unsigned li = 0; li < 2; ++li)
            for (auto col : e.w.engram_cols[li]) hdr[3+li] |= 1u<<col;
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
            uint32_t ph[5] = {};
            std::memcpy(ph, ex.peer[p], sizeof(ph));
            if (ph[0] != kCmdReady || ph[1] != cfg.qps_per_peer || ph[2] != signature) return HM_ENGINE_E_PROTOCOL;
            for (unsigned li = 3; li < 5; ++li) {
                if (hdr[li] & ph[li]) return HM_ENGINE_E_PROTOCOL;
                hdr[li] |= ph[li];
            }
        }
        if (hdr[3] != (1u<<HM_ENGRAM_COLS)-1 || hdr[3] != hdr[4]) return HM_ENGINE_E_PROTOCOL;
    }
    st = snapshot_start(e,cfg);
    if (st != HM_ENGINE_OK) return st;
    st = e.prefetch.start(e);
    if (st != HM_ENGINE_OK) return st;
    if (e.pingpong || e.cp_graph) start_prefill_worker(e);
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
    // If workspace_free bailed out on a wedged GPU stream with a detached worker
    // still referencing RDMA state, leave RDMA cleanup to OS process exit.
    if (e.fabric.rdma && !e.wedged_teardown &&
        (!e.fabric_fatal.load(std::memory_order_acquire) || !e.ws)) {
        hm_rdma_engine_destroy(e.fabric.rdma);
        e.fabric.rdma = nullptr;
    }
    e.fabric.connected = false;
    e.fabric_ready = false;
}

/* ---------------------------- plan serialization ------------------------ */
static void push32(std::vector<uint32_t> &v, uint32_t x) { v.push_back(x); }
static uint32_t rd32(const std::vector<uint32_t> &v, size_t &i) { return i < v.size() ? v[i++] : 0; }

hm_engine_status_t plan_build_words(const StepPlan &plan, std::vector<uint32_t> &words) {
    words.clear();
    if (plan.rows.size() > kMaxRows || plan.slots.size() > HM_STEP_MAX_SLOTS ||
        (plan.spec_verify && plan.rows.size() > kSpecBatchRows)) return HM_ENGINE_E_CAPACITY;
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
    for (auto pins : plan.prefix_pins) {
        push32(words,uint32_t(pins));
        push32(words,uint32_t(pins >> 32));
    }
    // The row journal is live only for verification. A plain decode should
    // never pay for an empty 576-word proposal array on the wire.
    if (plan.spec_verify)
        words.insert(words.end(),plan.spec_drafts,plan.spec_drafts+plan.rows.size());
    for (const auto &sm : plan.slots) {
        push32(words, sm.seq_id);
        push32(words, sm.pos);
        push32(words, sm.token_count);
        push32(words, uint32_t(sm.kind) | (uint32_t(sm.flags) << 8) | (uint32_t(sm.deferred) << 16));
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
        for (auto cut : sm.prefix.cuts) push32(words,cut);
        push32(words, sm.total_prompt_tokens);
        push32(words, sm.late_flags);
        push32(words, sm.draft_source);
        push32(words, sm.prefix_start);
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
        } else if (slot.kind || slot.token_count > kSpecMaxRows ||
                   (!(slot.sp.flags & 1u) && (slot.token_count != 1 || slot.draft_source)) ||
                   ++decodes > kSpecSlots) return false;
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
    for (auto &pins : plan.prefix_pins) {
        pins = rd32(words,i);
        pins |= uint64_t(rd32(words,i)) << 32;
    }
    if (nslots > HM_STEP_MAX_SLOTS || nrows > kMaxRows || plan.spec_verify > 1 ||
        total != kPlanHeaderWords + nslots*kPlanSlotWords + nrows*(7+plan.spec_verify) ||
        (plan.spec_verify && (!nrows || nrows > (nslots == 1 ? kSpecMaxRows : kSpecBatchRows) || !nslots))) {
        plan.clear();
        return;
    }
    if (plan.spec_verify)
        for (unsigned j = 0; j < nrows; ++j) plan.spec_drafts[j] = rd32(words,i);
    plan.slots.resize(nslots);
    for (uint32_t s = 0; s < nslots; ++s) {
        auto &sm = plan.slots[s];
        sm.seq_id = rd32(words, i);
        sm.pos = rd32(words, i);
        sm.token_count = rd32(words, i);
        uint32_t kf = rd32(words, i);
        sm.kind = uint8_t(kf & 0xff);
        sm.flags = uint8_t(kf >> 8);
        sm.deferred = (kf & (1u << 16)) != 0;
        if ((kf >> 17) || (sm.deferred && (!plan.spec_verify || sm.kind || sm.token_count < 2 ||
                                           sm.token_count > kMtpBlock+1))) {
            plan.clear();
            return;
        }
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
        for (auto &cut : sm.prefix.cuts) cut = rd32(words,i);
        sm.total_prompt_tokens = rd32(words,i);
        sm.late_flags = rd32(words,i);
        sm.draft_source = rd32(words,i);
        sm.prefix_start = rd32(words,i);
        if (sm.total_prompt_tokens > HM_CONTEXT_MAX ||
            sm.prefix_start > HM_CONTEXT_MAX ||
            (sm.late_flags & ~HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS) ||
            sm.draft_source > HM_DRAFT_SOURCE_POOL ||
            !sm.prefix.valid() || (sm.total_prompt_tokens && sm.prefix.target > sm.total_prompt_tokens) ||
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

// Rebalance at verification time because the scheduler can admit new slots,
// remove finished sequences, mix in prefill or supply an external seed.
static hm_engine_status_t batch_draft_counts(Engine &e, const hm_step_batch_t &batch,
                                             uint32_t *counts, bool &verify) {
    if (batch.n_slots < 2) return HM_ENGINE_OK;
    DraftQuota quotas[kSpecSlots];
    uint32_t decodes = 0, prefill = 0;
    unsigned active = std::count_if(batch.slots,batch.slots+batch.n_slots,
                                    [](auto &slot) { return !slot.kind; });
    bool any = false;
    for (unsigned i = 0; i < batch.n_slots; ++i) {
        const auto &slot = batch.slots[i];
        if (slot.kind == 3) continue;
        if (slot.kind == 1 && !prefill && (batch.flags & kPrefillRing)) {
            auto *seq = seq_lookup(e,slot.seq_id,false);
            if (seq && seq->emitted && seq->history.end > seq->processed) return HM_ENGINE_OK;
            prefill = slot.token_count;
            continue;
        }
        if (slot.kind || slot.token_count != 1 || !(slot.flags & 1u) || ++decodes > kSpecSlots)
            return HM_ENGINE_OK;
        auto *s = seq_lookup(e, slot.seq_id, false);
        if (!s) return HM_ENGINE_OK;
        // Adaptive batches can share a target pass with plain, anchor-only
        // requests. The nonadaptive control keeps its all-or-nothing policy.
        bool enabled = s->sp.flags & 1u;
        if (!enabled && !e.adaptive) return HM_ENGINE_OK;
        auto count = enabled ? std::min(s->available_drafts(),
                                        s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k)) : 0u;
        auto plan = spec_verify_plan(count,s->pending_drafts,s->processed,s->emitted,s->sp.max_tokens);
        if (!plan.rows) return HM_ENGINE_E_CAPACITY;
        quotas[i] = DraftQuota(*s,plan.drafts,e.adaptive);
        counts[i] = 1;
        any |= plan.drafts != 0;
    }
    if (!any || prefill+decodes >= kSpecBatchRows) return HM_ENGINE_OK;
    verify = true;
    allocate_drafts({quotas,batch.n_slots},kSpecBatchRows-prefill-decodes);
    for (unsigned i = 0; i < batch.n_slots; ++i) counts[i] += quotas[i].granted;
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
        if (!cancelled) plan.pin(request.id);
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

    // Phase 1: Validate every slot before mutating Engine state, allocating SeqState slots,
    // sending RDMA vision-cancel commands, or writing tenant embeddings to e.img_embed.
    uint32_t needed_new_seqs = 0;
    uint32_t non_image_rows = 0;
    for (uint32_t si = 0; si < batch.n_slots; ++si) {
        const hm_step_slot_t &slot = batch.slots[si];
        if (slot.total_prompt_tokens > HM_CONTEXT_MAX ||
            (slot.late_flags & ~HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS))
            return HM_ENGINE_E_PROTOCOL;
        for (unsigned j = 0; j < si; ++j)
            if (batch.slots[j].seq_id == slot.seq_id) return HM_ENGINE_E_PROTOCOL;
        if (slot.kind == 3) continue;
        if (slot.kind > 2 || slot.token_count == 0 ||
            slot.token_count > HM_STEP_PREFILL_RING_TOKENS)
            return HM_ENGINE_E_PROTOCOL;
        if (uint32_t(slot.token_offset) > tokens.size() ||
            uint32_t(slot.token_count) > tokens.size() - uint32_t(slot.token_offset))
            return HM_ENGINE_E_PROTOCOL;
        SeqState *existing = seq_lookup(e, slot.seq_id, false);
        if (!existing) ++needed_new_seqs;
        const uint32_t processed = existing ? existing->processed : 0;
        const uint32_t emitted = existing ? existing->emitted : 0;
        const uint32_t pruned_target = existing ? existing->pruned_target : 0;
        const uint32_t prefix_end = existing ? existing->prefix_end : 0;
        const size_t avail_images = existing
            ? (existing->images.size() > existing->next_image
                   ? existing->images.size() - existing->next_image
                   : 0)
            : (e.pending_images.count(slot.seq_id) ? e.pending_images.at(slot.seq_id).size() : 0);
        const bool has_any_images = existing
            ? !existing->images.empty()
            : (e.pending_images.count(slot.seq_id) && !e.pending_images.at(slot.seq_id).empty());
        if (pruned_target &&
            (slot.kind != 1 || slot.total_prompt_tokens != pruned_target ||
             !(slot.late_flags & HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS) ||
             slot.pos != processed || batch.n_slots != 1))
            return HM_ENGINE_E_PROTOCOL;
        PrefixRequest pending_req{};
        auto pending = e.pending_prefix.find(slot.seq_id);
        if (pending != e.pending_prefix.end()) {
            if (slot.kind != 1 || !(slot.flags & 2u) || processed || has_any_images)
                return HM_ENGINE_E_PROTOCOL;
            pending_req = pending->second;
            if (!pending_req.valid() ||
                (slot.total_prompt_tokens && pending_req.target > slot.total_prompt_tokens))
                return HM_ENGINE_E_PROTOCOL;
        }
        uint32_t start_pos = processed;
        if (slot.kind == 1 && (slot.flags & 2u)) {
            if (processed) return HM_ENGINE_E_PROTOCOL;
            if (pending_req.id != kNoPrefix)
                start_pos = uint32_t(e.prefixes[pending_req.id].pages.size()) * kWindow;
            if (slot.pos != start_pos) return HM_ENGINE_E_PROTOCOL;
        }
        if ((pending_req.target || prefix_end) &&
            (slot.kind != 1 || slot.pos != start_pos))
            return HM_ENGINE_E_PROTOCOL;
        const bool parked =
            existing && slot.kind == 1 && emitted && existing->history.end == start_pos + 1;
        const bool replay = parked && slot.pos == existing->history.end;
        if (parked && !replay &&
            (slot.pos != start_pos || tokens[slot.token_offset] != existing->history.at(start_pos)))
            return HM_ENGINE_E_PROTOCOL;
        if (uint64_t(start_pos) + replay + slot.token_count > HM_CONTEXT_MAX)
            return HM_ENGINE_E_CAPACITY;
        if (slot.kind == 1 && slot.total_prompt_tokens) {
            uint64_t end = uint64_t(start_pos) + slot.token_count + replay;
            if (end > slot.total_prompt_tokens ||
                (slot.late_flags && (slot.flags & 4u) && end != slot.total_prompt_tokens))
                return HM_ENGINE_E_PROTOCOL;
        }
        size_t img_placeholders = 0;
        for (uint32_t t = 0; t < slot.token_count; ++t) {
            uint32_t tok = tokens[slot.token_offset + t];
            if (tok == kImageToken) {
                if (pruned_target) return HM_ENGINE_E_PROTOCOL;
                if (pending_req.target || prefix_end) return HM_ENGINE_E_INVALID;
                ++img_placeholders;
            }
        }
        if (img_placeholders > avail_images) return HM_ENGINE_E_INVALID;
        if (!img_placeholders) {
            const uint32_t slot_rows = slot.token_count + uint32_t(replay);
            if (non_image_rows > uint32_t(kMaxRows) ||
                slot_rows > uint32_t(kMaxRows) - non_image_rows)
                return HM_ENGINE_E_CAPACITY;
            non_image_rows += slot_rows;
        }
    }
    if (needed_new_seqs > 0) {
        uint32_t free_slots = 0;
        for (SeqState *slot : e.slot_seq)
            if (!slot) ++free_slots;
        if (needed_new_seqs > free_slots) return HM_ENGINE_E_CAPACITY;
    }

    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    bool batch_verify = false;
    for (unsigned i = 0; i < batch.n_slots; ++i) {
        auto &slot = batch.slots[i];
        if (slot.kind || !e.suffix_limit) continue;
        if (auto *s = seq_lookup(e,slot.seq_id,false); s && (s->sp.flags & 1u))
            apply_external_seed(e,*s,e.suffix_limit);
    }
    auto spec_status = batch_draft_counts(e, batch, counts, batch_verify);
    if (spec_status != HM_ENGINE_OK) return spec_status;
    unsigned consumed_images[HM_STEP_MAX_SLOTS]{};
    // Image placeholders expand to a variable number of rows outside the spec budget.
    if (batch_verify && std::find(tokens.begin(),tokens.end(),kImageToken) != tokens.end())
        batch_verify = false;

    // Track newly allocated SeqStates and embedded images so any late error (e.g.
    // vision_embed failure or kMaxRows expansion overflow) rolls back cleanly.
    std::vector<uint32_t> created_seqs;
    std::vector<uint32_t> cancel_slots;
    bool committed = false;
    struct RollbackGuard {
        Engine &e;
        StepPlan &plan;
        std::vector<uint32_t> &created_seqs;
        bool &committed;
        ~RollbackGuard() {
            if (committed) return;
            if (plan.n_image_rows && e.img_embed) {
                if (hipMemsetAsync(e.img_embed, 0, size_t(plan.n_image_rows) * kHidden * 2,
                                   static_cast<hipStream_t>(e.stream)) != hipSuccess)
                    e.fabric_fatal = true;
            }
            for (uint32_t id : created_seqs) {
                auto it = e.seqs.find(id);
                if (it == e.seqs.end()) continue;
                SeqState *s = it->second;
                if (!s->images.empty()) e.pending_images[id] = std::move(s->images);
                if (s->has_sample) e.pending_sp[id] = s->sp;
                if (s->slot >= 0 && size_t(s->slot) < e.slot_seq.size() && e.slot_seq[s->slot] == s)
                    e.slot_seq[s->slot] = nullptr;
                e.seqs.erase(it);
                delete s;
            }
            plan.clear();
        }
    } rollback{e, plan, created_seqs, committed};

    for (uint32_t si = 0; si < batch.n_slots; ++si) {
        const hm_step_slot_t &slot = batch.slots[si];
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.kind = slot.kind;
        meta.flags = slot.flags;
        meta.total_prompt_tokens = slot.total_prompt_tokens;
        meta.late_flags = slot.late_flags;
        if (auto it = e.seeds.find(slot.seq_id); e.suffix_limit && it != e.seeds.end())
            meta.draft_source = it->second.source;
        if (slot.kind == 3) {
            // If an active vision stage belongs to this cancelled seq and a later slot
            // embeds a new image, clear the stage in slot order after Phase 1 validation
            // so vision_embed does not reject a valid [cancel X, prefill Y+image] batch.
            if (e.vision_stage.cursor && e.vision_stage.seq_id == slot.seq_id) {
                bool later_image = false;
                for (uint32_t sj = si + 1; sj < batch.n_slots && !later_image; ++sj) {
                    const hm_step_slot_t &ns = batch.slots[sj];
                    if (ns.kind == 3) continue;
                    for (uint32_t t = 0; t < ns.token_count; ++t) {
                        if (tokens[ns.token_offset + t] == kImageToken) {
                            later_image = true;
                            break;
                        }
                    }
                }
                if (later_image) {
                    auto &stage = e.vision_stage;
                    auto st = stage.next == kVisionLayers ? HM_ENGINE_OK :
                        vision_command(e, kCmdVisionCancel, stage.next, 0);
                    if (scrub_vision(e, 0, true) != hipSuccess) {
                        e.fabric_fatal = true;
                        return HM_ENGINE_E_HIP;
                    }
                    if (st != HM_ENGINE_OK) return st;
                }
            }
            meta.pos = slot.pos;
            cancel_slots.push_back(slot.seq_id);
            plan.slots.push_back(meta);
            continue;
        }
        const bool existed = e.seqs.contains(slot.seq_id);
        SeqState *s = seq_lookup(e, slot.seq_id, true);
        if (!s) return HM_ENGINE_E_CAPACITY;
        if (!existed) created_seqs.push_back(slot.seq_id);
        auto pending = e.pending_prefix.find(slot.seq_id);
        if (pending != e.pending_prefix.end()) {
            meta.prefix = pending->second;
        }
        meta.sp = s->sp;
        uint32_t start_pos = s->processed;
        if (slot.kind == 1 && (slot.flags & 2u)) {
            if (meta.prefix.id != kNoPrefix)
                start_pos = uint32_t(e.prefixes[meta.prefix.id].pages.size())*kWindow;
        }
        // Parked history includes the final emitted token. KV ends just before it.
        const bool parked = slot.kind == 1 && s->emitted && s->history.end == start_pos+1;
        const bool replay = parked && slot.pos == s->history.end;
        meta.pos = start_pos;
        meta.prefix_start = meta.prefix.id != kNoPrefix ? start_pos : s->prefix_start;
        uint32_t slot_index = uint32_t(plan.slots.size());
        plan.slots.push_back(meta);
        if ((batch_verify && !slot.kind) || (slot.kind == 0 && batch.n_slots == 1 && slot.token_count == 1 &&
                             (s->sp.flags & 1u) && s->available_drafts() > 0)) {
            uint32_t count = batch_verify ? counts[si] :
                spec_verify_plan(s->available_drafts(), s->pending_drafts, start_pos,
                                 s->emitted, s->sp.max_tokens).rows;
            if (!count) return HM_ENGINE_E_CAPACITY;
            plan.spec_verify = 1;
            if (count == 1)
                plan.slots[slot_index].draft_source = 0;
            else if (s->suffix_hit && !meta.draft_source)
                plan.slots[slot_index].draft_source = HM_DRAFT_SOURCE_SUFFIX;
            plan.slots[slot_index].deferred = count > 1 && s->offer.count && !meta.draft_source;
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
        if (!slot.kind) plan.slots[slot_index].draft_source = 0;
        bool emit = (slot.flags & 1u) != 0;
        uint32_t row_start = uint32_t(plan.rows.size());
        if (replay) {
            plan.rows.push_back({slot.seq_id,start_pos,s->history.at(start_pos),0,slot_index,UINT32_MAX,1});
            ++start_pos;
        }
        for (uint32_t t = 0; t < slot.token_count; ++t) {
            uint32_t tok = tokens[slot.token_offset + t];
            if (start_pos >= HM_CONTEXT_MAX || plan.rows.size() >= kMaxRows) return HM_ENGINE_E_CAPACITY;
            if (tok == kImageToken) {
                auto index = s->next_image+consumed_images[si];
                if (index >= s->images.size()) return HM_ENGINE_E_INVALID;
                ImageStore &img = s->images[index];
                int llh = 0, llw = 0;
                auto vst = vision_embed(e,img,plan.n_image_rows,
                    std::min<size_t>(kMaxRows-plan.rows.size(),HM_CONTEXT_MAX-start_pos),llh,llw);
                if (vst != HM_ENGINE_OK) return vst;
                ++consumed_images[si];
                uint32_t n_llm = uint32_t(llh*llw);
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
    // Commit cancel-slot side effects only after all slots and vision embeddings succeed.
    for (uint32_t cancel_id : cancel_slots) {
        auto &stage = e.vision_stage;
        if (stage.cursor && stage.seq_id == cancel_id) {
            auto st = stage.next == kVisionLayers ? HM_ENGINE_OK :
                vision_command(e, kCmdVisionCancel, stage.next, 0);
            if (scrub_vision(e, 0, true) != hipSuccess) {
                e.fabric_fatal = true;
                return HM_ENGINE_E_HIP;
            }
            if (st != HM_ENGINE_OK) return st;
        }
        e.pending_images.erase(cancel_id);
        e.pending_sp.erase(cancel_id);
        e.seeds.erase(cancel_id);
    }
    for (unsigned i = 0; i < plan.slots.size(); ++i) {
        const auto &slot = plan.slots[i];
        if (!slot.kind) e.seeds.erase(slot.seq_id);
        if (consumed_images[i]) e.seqs.at(slot.seq_id)->next_image += consumed_images[i];
    }
    committed = true;
    return HM_ENGINE_OK;
}

hm_engine_status_t step_plan_broadcast(Engine &e, StepPlan &plan, bool is_rank0) {
    auto &words = e.plan_words_buf;
    uint32_t n = 0;
    if (is_rank0) {
        auto status = plan_build_words(plan, words);
        if (status != HM_ENGINE_OK) return status;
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
        if (n < kPlanHeaderWords || n > kMaxPlanWords) return HM_ENGINE_E_PROTOCOL;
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

// The embedding rows belong to this plan on every rank. Order their wipe
// after the last image_merge and before the next user of the same stream.
static hm_engine_status_t execute_and_clear_images(Engine &e, const StepPlan &plan,
                                                    hm_token_cb_t cb, void *ctx) {
    if (plan.n_image_rows && hipMemsetAsync(e.gather_buf, 0, kGatherBytes,
                                           static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    auto st = forward_execute(e, plan, cb, ctx);
    if (plan.n_image_rows && hipMemsetAsync(e.img_embed, 0, size_t(plan.n_image_rows)*kHidden*2,
                                           static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    return st;
}

hm_engine_status_t run_step(Engine &e, const hm_step_batch_t &batch, hm_token_cb_t cb, void *ctx) {
    if (!e.fabric_ready || e.fabric_fatal) return HM_ENGINE_E_RDMA;
    if (e.cfg.rank != 0) return HM_ENGINE_E_PROTOCOL;
    // Hold step_mu for engine state while leaving fabric_mu unlocked during step_plan_build
    // (which runs rank-0 JPEG decode + ViT) so hb_thread keeps workers alive.
    std::lock_guard<std::mutex> slk(e.step_mu);
    if (e.fabric_fatal) return HM_ENGINE_E_RDMA;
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
    st = execute_and_clear_images(e, plan, cb, ctx);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: forward_execute failed: %d step=%llu hip_last=%d\n",
                     int(st), static_cast<unsigned long long>(batch.step_id),
                     int(hipPeekAtLastError()));
        e.fabric_fatal = true;
        return st;
    }
    snapshot_publish(e);
    e.last_step_id = batch.step_id;
    return HM_ENGINE_OK;
}

// Run between steps, in the same slot order on every rank. Even an I/O
// failure participates in the acknowledgement so a peer cannot serve stale data.
static hm_engine_status_t purge_rank(Engine &e, uint64_t scope) {
    bool ok = scrub_vision(e, scope) == hipSuccess;
    auto matches = [&](const auto &images) {
        return !images.empty() && images.front().scope_hash == scope;
    };
    for (auto it = e.pending_images.begin(); it != e.pending_images.end();) {
        if (matches(it->second)) {
            it = e.pending_images.erase(it);
        } else {
            ++it;
        }
    }
    for (auto &[id,seq] : e.seqs) {
        if (!matches(seq->images)) continue;
        seq->images.clear();
        seq->next_image = 0;
    }
    try { purge_prefixes(e,scope); }
    catch (...) { ok = false; }
    try {
        if (e.snapshot_files && !e.snapshot_files->purge(scope)) ok = false;
    } catch (...) { ok = false; }
    if (e.fabric.connected && !e.fabric_fatal) {
        hm_rdma_inline_exchange_t ex{};
        ex.length = 12;
        std::memcpy(ex.local,&scope,sizeof(scope));
        ex.local[8] = ok;
        auto st = exchange_inline(e,ex,30000000000ULL);
        if (st != HM_ENGINE_OK) return st;
        for (auto &peer : ex.peer)
            if (std::memcmp(peer,ex.local,ex.length)) return HM_ENGINE_E_PROTOCOL;
    }
    if (e.fabric_fatal) return HM_ENGINE_E_RDMA;
    return ok ? HM_ENGINE_OK : HM_ENGINE_E_LOAD;
}

hm_engine_status_t run_worker(Engine &e) {
    if (!e.fabric_ready) return HM_ENGINE_E_RDMA;
    unsigned next_layer = 0;
    for (;;) {
        uint32_t cmd = 0, word_count = 0, step_lo = 0;
        hm_engine_status_t st =
            exchange_cmd(e, kCmdHeartbeat, 0, 0, &cmd, &word_count, &step_lo, true);
        if (st != HM_ENGINE_OK) return st;
        if (cmd == kCmdHeartbeat) continue;
        if (cmd == kCmdShutdown) return HM_ENGINE_OK;
        if (cmd == kCmdVisionSlice || cmd == kCmdVisionCancel) {
            const bool cancel = cmd == kCmdVisionCancel;
            if (word_count != next_layer || step_lo != unsigned(!cancel) ||
                (cancel && !next_layer)) return HM_ENGINE_E_PROTOCOL;
            st = vision_ack(e,cmd,word_count,step_lo);
            if (st != HM_ENGINE_OK) return st;
            next_layer = cancel || next_layer+1 == kVisionLayers ? 0 : next_layer+1;
            continue;
        }
        if (cmd == kCmdPurge) {
            next_layer = 0;
            uint64_t scope = word_count | (uint64_t(step_lo)<<32);
            if (!scope) return HM_ENGINE_E_PROTOCOL;
            st = purge_rank(e,scope);
            if (st != HM_ENGINE_OK) return st;
            continue;
        }
        if (cmd != kCmdStep || word_count < kPlanHeaderWords || word_count > kMaxPlanWords)
            return HM_ENGINE_E_PROTOCOL;
        auto &words = e.plan_words_buf;
        words.resize(word_count);
        st = broadcast_words(e, words.data(), word_count, false);
        if (st != HM_ENGINE_OK) return st;
        auto &plan = e.plan;
        plan_parse_words(words, plan);
        if ((next_layer && plan.n_image_rows) || plan.step_id == 0 || uint32_t(plan.step_id) != step_lo ||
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
        st = execute_and_clear_images(e, plan, nullptr, nullptr);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr,
                         "halomesh_runtime: worker forward_execute failed: %d step=%llu hip_last=%d\n",
                         int(st), static_cast<unsigned long long>(plan.step_id),
                         int(hipPeekAtLastError()));
            e.fabric_fatal.store(true, std::memory_order_release);
            return st;
        }
        snapshot_publish(e);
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
        auto &e = static_cast<Engine &>(*eng);
        engine_release_fabric(e);
        if (e.wedged_teardown) {
            // Leave Engine alive until _exit(1) so a detached prefill worker cannot
            // UAF Engine/Worker state and ~CpProgram() cannot block on a wedged GPU queue.
            return;
        }
        tokenizer_free(e);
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
    if (ptr) report_cleanup(hipHostFree(ptr));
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
    return hm_engine_attach_prefix_ex(eng,seq_id,scope_hash,tokens,token_count,nullptr,0,
                                      out_matched_tokens,nullptr,nullptr);
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_attach_prefix_ex(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash, const uint32_t *tokens,
    uint32_t token_count, const uint32_t *boundaries, uint32_t boundary_count,
    uint32_t *out_matched_tokens, uint32_t *first_diff, uint32_t *system_tools) {
    if (first_diff) *first_diff = UINT32_MAX;
    if (system_tools) *system_tools = 0;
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
        if (boundary_count > token_count/kWindow || (boundary_count && !boundaries))
            return HM_ENGINE_E_INVALID;
        for (unsigned i = 0; i < boundary_count; ++i)
            if (!boundaries[i] || boundaries[i]%kWindow || boundaries[i] > token_count ||
                (i && boundaries[i] <= boundaries[i-1])) return HM_ENGINE_E_INVALID;
        uint32_t id = find_prefix(*eng, scope_hash, tokens, token_count);
        if (id > kNoPrefix) return HM_ENGINE_E_PROTOCOL;
        uint32_t matched = id == kNoPrefix ? 0 : eng->prefixes[id].token_end;
        auto cuts = select_cuts(token_count,matched,{boundaries,boundary_count},eng->prefix_budget);
        auto diff = eng->divergence(scope_hash,{tokens,token_count});
        eng->pending_prefix.emplace(seq_id, PrefixRequest{scope_hash,token_count/kWindow*kWindow,id,cuts});
        *out_matched_tokens = matched;
        if (first_diff) *first_diff = diff;
        if (system_tools && boundary_count) *system_tools = boundaries[0]/kWindow;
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
    return hm_engine_set_seq_images_scoped(eng,seq_id,0,images,n_images);
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_vision_slice(
    hm_engine_t *eng, uint32_t seq_id, uint64_t *cursor, uint32_t *ready) {
    if (!eng || eng->cfg.rank || !cursor || !ready) return HM_ENGINE_E_INVALID;
    *ready = 0;
    try {
        std::lock_guard lock(eng->step_mu);
        auto &e = *eng;
        if (!e.fabric_ready || !e.fabric.connected || e.fabric_fatal) return HM_ENGINE_E_RDMA;
        auto &stage = e.vision_stage;
        if (*cursor != stage.cursor || (stage.cursor && stage.seq_id != seq_id) ||
            stage.next == kVisionLayers || e.vision_serial == UINT64_MAX)
            return HM_ENGINE_E_PROTOCOL;
        if (e.vision_wmma || !e.load_done || !e.w.vision_full_dev ||
            e.w.vision_blocks.size() != kVisionLayers || e.vision_scratch_bytes < kVisionScratchBytes ||
            !e.vision_scratch || !e.vision_upload || !e.device_error || !e.img_embed)
            return HM_ENGINE_E_INVALID;
        auto *seq = seq_lookup(e,seq_id,false);
        auto pending = e.pending_images.find(seq_id);
        if (!seq && pending == e.pending_images.end()) return HM_ENGINE_E_INVALID;
        auto &images = seq ? seq->images : pending->second;
        auto index = seq ? seq->next_image : 0u;
        if (index >= images.size()) return HM_ENGINE_E_INVALID;
        ops::set_ctx(e.stream,e.device_error);
        clear_device_error(e);
        auto st = vision_embed(e,images[index],0,1024,stage.h,stage.w,&stage);
        if (st != HM_ENGINE_OK) {
            if (st == HM_ENGINE_E_HIP || st == HM_ENGINE_E_RDMA || stage.cursor)
                e.fabric_fatal = true;
            if (scrub_vision(e,0,true) != hipSuccess) {
                e.fabric_fatal = true;
                return HM_ENGINE_E_HIP;
            }
            return st;
        }
        stage.seq_id = seq_id;
        stage.cursor = ++e.vision_serial;
        *cursor = stage.cursor;
        *ready = stage.next == kVisionLayers;
        return HM_ENGINE_OK;
    } catch (...) {
        return HM_ENGINE_E_CAPACITY;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_purge_scope(hm_engine_t *eng, uint64_t scope) {
    if (!eng || eng->cfg.rank || !scope) return HM_ENGINE_E_INVALID;
    try {
        std::lock_guard step(eng->step_mu);
        std::lock_guard fabric(eng->fabric_mu);
        if (eng->fabric.connected && !eng->fabric_fatal) {
            auto st = exchange_cmd(*eng,kCmdPurge,uint32_t(scope),uint32_t(scope>>32),nullptr,nullptr,nullptr);
            if (st != HM_ENGINE_OK) eng->fabric_fatal = true;
        }
        auto st = purge_rank(*eng,scope);
        if (eng->fabric.connected && st != HM_ENGINE_OK) eng->fabric_fatal = true;
        return st;
    } catch (...) {
        return HM_ENGINE_E_PROTOCOL;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_images_scoped(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash,
    const hm_runtime_image_t *images, uint32_t n_images) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK) return HM_ENGINE_E_INVALID;
        if (n_images && !images) return HM_ENGINE_E_INVALID;
        if (n_images > 32) return HM_ENGINE_E_CAPACITY;
        // Copy outside step_mu, but never install across a completed purge.
        uint64_t epoch;
        {
            std::lock_guard lock(eng->step_mu);
            epoch = eng->vision_cache.epoch;
        }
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
            img.scope_hash = scope_hash;
            img.image_index = images[i].image_index;
            store.push_back(std::move(img));
        }
        std::sort(store.begin(), store.end(), [](const ImageStore &a, const ImageStore &b) {
            return a.image_index < b.image_index;
        });
        std::lock_guard<std::mutex> lk(eng->step_mu);
        if (eng->vision_cache.epoch != epoch || eng->pending_prefix.contains(seq_id) ||
            (eng->vision_stage.cursor && eng->vision_stage.seq_id == seq_id))
            return HM_ENGINE_E_INVALID;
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

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_seed_drafts(
    hm_engine_t *eng, uint32_t seq_id, const uint32_t *tokens, uint32_t count, uint32_t source) {
    try {
        if (!eng || eng->cfg.rank || (count && (!tokens || source < HM_DRAFT_SOURCE_SUFFIX ||
                                               source > HM_DRAFT_SOURCE_POOL)))
            return HM_ENGINE_E_INVALID;
        if (count > kSpecMaxDrafts) return HM_ENGINE_E_CAPACITY;
        for (unsigned i = 0; i < count; ++i)
            if (tokens[i] >= kVocab) return HM_ENGINE_E_INVALID;
        if (count && !eng->suffix_limit) return HM_ENGINE_OK;
        std::lock_guard<std::mutex> lock(eng->step_mu);
        if (!count) {
            eng->seeds.erase(seq_id);
            if (auto *s = seq_lookup(*eng,seq_id,false); s && s->external_source) {
                s->external_source = s->pending_draft_count = 0;
                s->pending_q_deterministic = s->suffix_hit = false;
            }
        } else {
            if (eng->seeds.size() >= HM_STEP_MAX_SLOTS && !eng->seeds.contains(seq_id))
                return HM_ENGINE_E_CAPACITY;
            eng->seeds.insert_or_assign(seq_id,Engine::Seed{source,{tokens,tokens+count}});
        }
        return HM_ENGINE_OK;
    } catch (...) { return HM_ENGINE_E_CAPACITY; }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_set_text_mode(
    hm_engine_t *eng, uint32_t mode) {
    try {
        if (!eng || eng->cfg.rank || mode > 1) return HM_ENGINE_E_INVALID;
        std::lock_guard<std::mutex> lock(eng->step_mu);
        if (eng->omit_text != bool(mode)) {
            for (auto &[id,s] : eng->seqs) s->pending_utf8.clear();
            eng->omit_text = mode;
        }
        return HM_ENGINE_OK;
    } catch (...) { return HM_ENGINE_E_CAPACITY; }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_health(const hm_engine_t *eng) {
    if (!eng) return HM_ENGINE_E_INVALID;
    if (!eng->fabric_ready || eng->fabric_fatal.load(std::memory_order_acquire))
        return HM_ENGINE_E_RDMA;
    return HM_ENGINE_OK;
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_run_worker_loop(hm_engine_t *eng) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK) return HM_ENGINE_E_INVALID;
        auto st = run_worker(*eng);
        if (st != HM_ENGINE_OK) eng->fabric_fatal.store(true, std::memory_order_release);
        return st;
    } catch (...) {
        eng->fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_CAPACITY;
    }
}
