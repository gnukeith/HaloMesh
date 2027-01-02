#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "dspine2_save_batch.hpp"
#include "engram_allgather.hpp"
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
static constexpr uint32_t kCmdRevoke = 0x484D5256u;
static constexpr uint32_t kRevokeVersion = 3u;
static constexpr uint32_t kRevokeAckBytes = 12u;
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
    profile = {};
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
    profile = {};
}

hm_engine_status_t DecodeGraph::reset_checked() {
    hm_engine_status_t status = HM_ENGINE_OK;
    if (exec) {
        const hipError_t rc = hipGraphExecDestroy(static_cast<hipGraphExec_t>(exec));
        if (rc != hipSuccess) {
            report_cleanup(rc);
            status = HM_ENGINE_E_HIP;
        }
    }
    exec = tx = nullptr;
    profile = {};
    return status;
}

void report_cleanup(int status) {
    if (status != hipSuccess)
        std::fprintf(stderr,"halomesh_runtime: HIP cleanup failed: %s\n",
                     hipGetErrorString(static_cast<hipError_t>(status)));
}

static void emit_step_profile_lines(Engine &e, uint64_t step);

static void wipe_images_vec(std::vector<ImageStore> &images) {
    for (auto &img : images) {
        scrub_host_vec(img.bytes, false);
        scrub_host_string(img.media_type);
        explicit_bzero(img.vision_key.data(), img.vision_key.size());
        img.scope_hash = 0;
        img.vision_policy = 0;
        img.has_vision_key = false;
        img.encoded = false;
        img.n_llm_h = img.n_llm_w = img.n_vit_h = img.n_vit_w = 0;
        img.n_llm = 0;
    }
    images.clear();
}

static void wipe_seq_state(SeqState &s) {
    scrub_host_vec(s.pages, false);
    explicit_bzero(s.eng_hist, sizeof(s.eng_hist));
    explicit_bzero(&s.rng, sizeof(s.rng));
    explicit_bzero(&s.sp, sizeof(s.sp));
    explicit_bzero(&s.offer, sizeof(s.offer));
    explicit_bzero(&s.prefix, sizeof(s.prefix));
    explicit_bzero(&s.cuts, sizeof(s.cuts));
    explicit_bzero(&s.captures, sizeof(s.captures));
    s.history.scrub();
    wipe_images_vec(s.images);
    scrub_host_vec(s.pending_image_order, false);
    explicit_bzero(s.pending_drafts, sizeof(s.pending_drafts));
    s.pending_draft_count = 0;
    scrub_host_vec(s.pending_q_probs, false);
    explicit_bzero(s.pending_q_sharded_rows, sizeof(s.pending_q_sharded_rows));
    scrub_host_vec(s.pending_q_sparse, false);
    scrub_host_string(s.pending_utf8);
}

// Scope zero is teardown. Scrub the entire allocation, including unused slot
// tails and uninstalled rows left by interrupted copies, before freeing it.
static hipError_t scrub_vision(Engine &e, uint64_t scope, bool keep_cache = false,
                               bool strict_revoke = false, bool preserve_stage = false,
                               unsigned live_img_rows = 0, bool lane_b_synced = true) {
    auto stream = static_cast<hipStream_t>(e.stream);
    auto &cache = e.vision_cache;
    if (!preserve_stage) e.vision_stage = {};
    if (!keep_cache) {
        if (strict_revoke) cache.record_revoke(scope);
        else ++cache.epoch;
    }
    hipError_t result = hipSuccess;
    bool queued = false;
    auto zero = [&](void *ptr, size_t bytes) {
        if (!ptr || !bytes) return;
        queued = true;
        auto st = hipMemsetAsync(ptr, 0, bytes, stream);
        if (st != hipSuccess && result == hipSuccess) result = st;
    };
    if (!keep_cache && cache.capacity > cache.entries.size()) {
        if (result == hipSuccess) result = hipErrorInvalidValue;
    } else {
        for (unsigned i = 0; !keep_cache && i < cache.capacity; ++i) {
            auto &entry = cache.entries[i];
            const bool free_slot = !entry.used || !entry.scope_hash;
            if (scope && entry.scope_hash != scope) {
                if (!strict_revoke || !free_slot) {
                    if (strict_revoke && !free_slot &&
                        (entry.h <= 0 || entry.w <= 0 ||
                         uint64_t(entry.h) * uint64_t(entry.w) > 1024)) {
                        if (result == hipSuccess) result = hipErrorInvalidValue;
                    }
                    continue;
                }
            }
            if (scope && cache.pins[i] != 0) {
                if (result == hipSuccess) result = hipErrorInvalidValue;
                continue;
            }
            if (cache.data) zero(cache.rows(&entry), kVisionSlotBytes);
            entry = {};
        }
    }
    if (!preserve_stage || live_img_rows > 0)
        zero(e.vision_scratch, e.vision_scratch_bytes);
    if (!preserve_stage || live_img_rows == 0) {
        zero(e.img_embed, size_t(kMaxRows)*kHidden*sizeof(uint16_t));
    } else if (e.img_embed && live_img_rows < kMaxRows &&
               !(e.ws && e.ws_bytes)) {
        // Workspace-owned img_embed tail is part of the single Step-6 span.
        zero(e.img_embed + size_t(live_img_rows)*kHidden,
             size_t(kMaxRows - live_img_rows)*kHidden*sizeof(uint16_t));
    }
    const bool has_lane_b_gather = e.lane_b && e.lane_b->gather_buf;
    if (queued || e.vision_upload || e.gather_buf || (has_lane_b_gather && lane_b_synced)) {
        if (!strict_revoke && has_lane_b_gather && e.lane_b->stream) {
            auto bst = hipStreamSynchronize(static_cast<hipStream_t>(e.lane_b->stream));
            if (bst != hipSuccess) return bst;
        }
        auto st = hipStreamSynchronize(stream);
        // A failed fence cannot prove that DMA has stopped reading the host buffers.
        if (st != hipSuccess) return st;
    }
    if (e.vision_upload) explicit_bzero(e.vision_upload, kVisionUploadBytes);
    if (e.gather_buf) explicit_bzero(e.gather_buf, kGatherBytes);
    if (has_lane_b_gather && lane_b_synced) explicit_bzero(e.lane_b->gather_buf, kGatherBytes);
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

static void wipe_engine_host_maps(Engine &e) {
    for (auto &[id, imgs] : e.pending_images) wipe_images_vec(imgs);
    e.pending_images.clear();
    for (auto &[id, sp] : e.pending_sp) explicit_bzero(&sp, sizeof(sp));
    e.pending_sp.clear();
    for (auto &[id, sd] : e.seeds) scrub_host_vec(sd.tokens, false);
    e.seeds.clear();
    for (auto &[id, pr] : e.pending_prefix) explicit_bzero(&pr, sizeof(pr));
    e.pending_prefix.clear();
    for (auto &b : e.baselines) {
        scrub_host_vec(b.pages, false);
        b = {};
    }
    for (auto &cp : e.prefixes) {
        scrub_host_vec(cp.tail, false);
        scrub_host_vec(cp.pages, false);
        cp = {};
    }
    for (auto &ring : e.token_ring) scrub_host_vec(ring, false);
}

static bool stream_quiescent(void *stream) {
    return !stream || hipStreamQuery(static_cast<hipStream_t>(stream)) == hipSuccess;
}

void scrub_host_staging(Engine &e, bool dma_safe) {
    for (auto &ring : e.token_ring) scrub_host_vec(ring, false);
    scrub_host_vec(e.plan_words_buf, true);
    scrub_host_vec(e.emitted_buf, true);
    scrub_host_vec(e.p_probs_buf, true);
    scrub_host_vec(e.residual_buf, true);
    scrub_host_vec(e.dspine2_pkt_all, true);
    scrub_host_vec(e.dspine2_rank_ids, true);
    scrub_host_vec(e.dspine2_rank_vals, true);
    scrub_host_vec(e.plan.rows, false);
    scrub_host_vec(e.plan.slots, false);
    scrub_host_vec(e.dec_picks, false);
    explicit_bzero(e.plan.spec_drafts, sizeof(e.plan.spec_drafts));
    e.plan.clear();
    if (!dma_safe) return;
    constexpr size_t stage_bytes = size_t(kMaxRows) * kTopK * sizeof(uint32_t);
    if (e.host_gate_ids) explicit_bzero(e.host_gate_ids, stage_bytes);
    if (e.host_gate_routes) explicit_bzero(e.host_gate_routes, stage_bytes);
    if (e.host_job_rows) explicit_bzero(e.host_job_rows, stage_bytes);
    if (e.host_job_routes) explicit_bzero(e.host_job_routes, stage_bytes);
    if (e.attention_batches)
        explicit_bzero(e.attention_batches, size_t(2) * kLayers * sizeof(AttentionBatch));
    if (e.arg_host_buf)
        explicit_bzero(e.arg_host_buf, size_t(kMaxRows) * 2 * sizeof(uint32_t));
    scrub_host_vec(e.p_raw_buf, true);
    scrub_host_vec(e.p_raw_batch_buf, true);
    scrub_host_vec(e.gather_stage_buf, true);
    scrub_host_vec(e.dist_idx_buf, true);
    if (e.lane_b) scrub_host_vec(e.lane_b->dist_idx_buf, true);
    if (e.dspine2_host_stage && e.dspine2_host_stage_bytes)
        explicit_bzero(e.dspine2_host_stage, e.dspine2_host_stage_bytes);
}

// Teardown must not block forever on a held GPU producer event or transport
// call. Signal cancellation through the worker state machine, then wait for
// its exit marker without detaching it; a still-live thread keeps Engine alive.
static bool stop_prefill_worker_bounded(Engine &e,
                                        std::chrono::steady_clock::time_point deadline) {
    auto &w = e.worker;
    if (!w.thread.joinable()) return true;
    w.stop_requested.store(true, std::memory_order_release);
    w.state.store(Engine::PrefillWorker::Stop, std::memory_order_release);
    w.state.notify_one();
    while (!w.exited.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    w.thread.join();
    w.state.store(Engine::PrefillWorker::Idle, std::memory_order_release);
    w.stop_requested.store(false, std::memory_order_release);
    return true;
}

static void drop_sequences(Engine &e) {
    if (e.seqs.empty()) return;
    std::vector<SeqState *> all;
    for (auto &kv : e.seqs) all.push_back(kv.second);
    e.seqs.clear();
    for (SeqState *s : all) {
        if (s) {
            wipe_seq_state(*s);
            delete s;
        }
    }
}

static void emit_mr_ffn_telemetry(const Engine &e) {
    if (!e.decode_telemetry) return;
    const MrFfnStats s = e.mr_ffn_graphs ? e.mr_ffn_graphs->stats() : MrFfnStats{};
    const uint32_t shapes = e.mr_ffn_graphs ? e.mr_ffn_graphs->distinct_shapes() : 0u;
    const std::size_t execs = e.mr_ffn_graphs ? e.mr_ffn_graphs->executable_count() : 0u;
    std::fprintf(
        stderr,
        "[halomesh-telem] steps=%llu mr_ffn_mode=%u hits=%llu captures=%llu "
        "miss_cold=%llu miss_conflict=%llu miss_inelig=%llu miss_grouped=%llu "
        "shapes=%u execs=%zu\n",
        static_cast<unsigned long long>(e.step_counter),
        static_cast<unsigned>(e.multirun_ffn_graphs),
        static_cast<unsigned long long>(s.hits),
        static_cast<unsigned long long>(s.captures),
        static_cast<unsigned long long>(s.miss_cold),
        static_cast<unsigned long long>(s.miss_conflict),
        static_cast<unsigned long long>(s.miss_ineligible),
        static_cast<unsigned long long>(s.miss_grouped),
        shapes, execs);
}

bool workspace_free(Engine &e) {
    // Always poison signals and cancel EngramPrefetch before waiting on workers
    // so CpProgram::progress cannot circular-wait even when !fabric_fatal.
    poison_fatal_signals(e);
    e.prefetch.request_cancel();
    bool wedged = false;
    if (e.fabric_fatal.load(std::memory_order_acquire)) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        const bool a_idle = wait_stream_quiesce(e.stream, deadline);
        const bool b_idle = !e.lane_b || wait_stream_quiesce(e.lane_b->stream, deadline);
        if (!a_idle || !b_idle) {
            // A wedged GPU queue would block hipStreamSynchronize/hipFree forever
            // and prevent systemd from restarting the rank. Let process exit trigger
            // kernel KFD queue eviction and full memory reclamation instead.
            std::fprintf(stderr,
                         "halomesh_runtime: GPU stream did not quiesce after fatal error "
                         "(lane_a=%d lane_b=%d); skipping blocking teardown\n",
                         int(a_idle), int(b_idle));
            std::fflush(stderr);
            wedged = true;
        }
    }
    const bool snap_idle = snapshot_shutdown(e, wedged);
    e.snapshots.reset();
    e.snapshot_files.reset();
    if (wedged || !snap_idle) {
        if (!wedged) {
            std::fprintf(stderr,
                         "halomesh_runtime: snapshot stream did not quiesce; "
                         "skipping blocking teardown\n");
            std::fflush(stderr);
        }
        e.compute_lane.stop();
        const bool worker_stopped = stop_prefill_worker_bounded(
            e, std::chrono::steady_clock::now() + std::chrono::seconds(2));
        const bool dma_safe = stream_quiescent(e.stream) &&
                              (!e.lane_b || stream_quiescent(e.lane_b->stream));
        const bool prefetch_stopped = e.prefetch.stop_bounded(
            std::chrono::steady_clock::now() + std::chrono::seconds(2),
            worker_stopped && dma_safe);
        drop_sequences(e);
        wipe_engine_host_maps(e);
        scrub_host_staging(e, dma_safe);
        if (!worker_stopped || !prefetch_stopped) {
            std::fprintf(stderr,
                         "halomesh_runtime: %s did not stop; "
                         "retaining runtime allocation\n",
                         !worker_stopped ? "prefill worker" : "engram prefetch worker");
            std::fflush(stderr);
            return false;
        }
        return dma_safe;
    }
    e.compute_lane.stop();
    if (!stop_prefill_worker_bounded(e, std::chrono::steady_clock::now() +
                                           std::chrono::seconds(2))) {
        std::fprintf(stderr,
                     "halomesh_runtime: prefill worker did not stop; "
                     "retaining runtime allocation\n");
        std::fflush(stderr);
        const bool dma_safe = stream_quiescent(e.stream) &&
                              (!e.lane_b || stream_quiescent(e.lane_b->stream));
        (void)e.prefetch.stop_bounded(
            std::chrono::steady_clock::now() + std::chrono::seconds(2), false);
        drop_sequences(e);
        wipe_engine_host_maps(e);
        scrub_host_staging(e, dma_safe);
        return false;
    }
    const auto fence_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const bool a_idle = wait_stream_quiesce(e.stream, fence_deadline);
    const bool b_idle = !e.lane_b || wait_stream_quiesce(e.lane_b->stream, fence_deadline);
    if (!a_idle || !b_idle) {
        std::fprintf(stderr,
                     "halomesh_runtime: GPU stream did not quiesce during teardown; "
                     "retaining runtime allocation\n");
        std::fflush(stderr);
        (void)e.prefetch.stop_bounded(
            std::chrono::steady_clock::now() + std::chrono::seconds(2), false);
        drop_sequences(e);
        wipe_engine_host_maps(e);
        scrub_host_staging(e, false);
        return false;
    }
    bool streams_synced = true;
    if (e.stream)
        streams_synced = hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) == hipSuccess;
    if (e.lane_b && e.lane_b->stream) {
        auto stream = static_cast<hipStream_t>(e.lane_b->stream);
        if (hipStreamSynchronize(stream) != hipSuccess) streams_synced = false;
    }
    if (!streams_synced) {
        std::fprintf(stderr,
                     "halomesh_runtime: GPU stream fence failed during teardown; "
                     "retaining runtime allocation\n");
        std::fflush(stderr);
        (void)e.prefetch.stop_bounded(
            std::chrono::steady_clock::now() + std::chrono::seconds(2), false);
        drop_sequences(e);
        wipe_engine_host_maps(e);
        scrub_host_staging(e, false);
        return false;
    }
    if (!e.prefetch.stop_bounded(
            std::chrono::steady_clock::now() + std::chrono::seconds(2), true)) {
        std::fprintf(stderr,
                     "halomesh_runtime: engram prefetch worker did not stop; "
                     "retaining runtime allocation\n");
        std::fflush(stderr);
        drop_sequences(e);
        wipe_engine_host_maps(e);
        scrub_host_staging(e, true);
        return false;
    }
    scrub_host_staging(e, true);
    // scrub_vision owns both gather halves; keep lane_b alive until it runs.
    const auto scrub = scrub_vision(e, 0);
    report_cleanup(scrub);
    if (scrub == hipSuccess && e.stream) {
        auto s = static_cast<hipStream_t>(e.stream);
        if (e.ws && e.ws_bytes)
            report_cleanup(hipMemsetAsync(e.ws, 0, e.ws_bytes, s));
        if (e.kv_pages && e.kv_page_slot_count)
            report_cleanup(hipMemsetAsync(
                e.kv_pages, 0,
                (size_t(e.kv_page_slot_count) + unsigned(e.hip_graphs)) * HM_KV_PAGE_BYTES, s));
        report_cleanup(hipStreamSynchronize(s));
    }
    if (e.lane_b && e.lane_b->stream)
        report_cleanup(hipStreamDestroy(static_cast<hipStream_t>(e.lane_b->stream)));
    e.lane_b.reset();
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
    auto drop_event = [](void *&event) {
        if (event) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(event)));
        event = nullptr;
    };
    for (auto &event : e.cache_evt) drop_event(event);
    drop_event(e.split_start);
    drop_event(e.split_done);
    if (e.signals) {
        explicit_bzero(e.signals, 4096);
        report_cleanup(hipHostFree(e.signals));
        e.signals = nullptr;
    }
    if (e.gather_buf) { report_cleanup(hipHostFree(e.gather_buf)); e.gather_buf = nullptr; }
    if (e.prof) {
        emit_step_profile_lines(e, e.step_counter);
        e.prof->shutdown();
        e.prof.reset();
    }
    e.cp.reset();
    for (auto &graph : e.graphs) graph.reset();
    e.graphs.clear();
    for (auto &graph : e.long_attn_graphs) graph.reset();
    e.long_attn_graphs.clear();
    emit_mr_ffn_telemetry(e);
    if (e.mr_ffn_graphs) {
        (void)e.mr_ffn_graphs->destroy_all(
            [](DecodeGraph &g) { return g.reset_checked() == HM_ENGINE_OK; });
        e.mr_ffn_graphs.reset();
    }
    std::fill_n(e.warmed,std::size(kDecodeRows),false);
    std::fill_n(e.ffn_warmed,std::size(kDecodeRows),false);
    std::fill_n(e.long_attn_warmed,std::size(kDecodeRows),false);
    e.decode = nullptr;
    if (e.produced) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.produced)));
    if (e.consumed) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.consumed)));
    e.produced = e.consumed = nullptr;
    for (unsigned i = 0; i < HM_RDMA_MAX_SLOTS; ++i) {
        if (e.slot_consumed[i]) {
            report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.slot_consumed[i])));
            e.slot_consumed[i] = nullptr;
        }
        e.slot_consume_gen[i] = 0;
    }
    e.consume_gen = e.retired_consume_gen = 0;
    e.last_acquired_slot = UINT32_MAX;
    e.consuming = false;
    if (!e.seqs.empty()) {
        std::vector<SeqState *> all;
        for (auto &kv : e.seqs) all.push_back(kv.second);
        e.seqs.clear();
        for (SeqState *s : all) {
            if (s) {
                wipe_seq_state(*s);
                delete s;
            }
        }
    }
    if (e.experts_u2_dev) { report_cleanup(hipFree(e.experts_u2_dev)); e.experts_u2_dev = nullptr; }
    if (e.experts_dev) { report_cleanup(hipFree(e.experts_dev)); e.experts_dev = nullptr; }
    if (e.ws) { report_cleanup(hipFree(e.ws)); e.ws = nullptr; }
    e.ws_bytes = 0;
    e.dfly_global_kv = nullptr;
    e.prefix_storage = nullptr;
    wipe_engine_host_maps(e);
    if (e.host_gate_ids) { report_cleanup(hipHostFree(e.host_gate_ids)); e.host_gate_ids = nullptr; }
    if (e.host_gate_routes) { report_cleanup(hipHostFree(e.host_gate_routes)); e.host_gate_routes = nullptr; }
    if (e.host_job_rows) { report_cleanup(hipHostFree(e.host_job_rows)); e.host_job_rows = nullptr; }
    if (e.host_job_routes) { report_cleanup(hipHostFree(e.host_job_routes)); e.host_job_routes = nullptr; }
    if (e.gpu_sync_flag) {
        explicit_bzero(e.gpu_sync_flag, 4096);
        report_cleanup(hipHostFree(e.gpu_sync_flag));
        e.gpu_sync_flag = nullptr;
    }
    e.device_error_mirror = nullptr;
    if (e.attention_batches) { report_cleanup(hipHostFree(e.attention_batches)); e.attention_batches = nullptr; }
    if (e.arg_host_buf) { report_cleanup(hipHostFree(e.arg_host_buf)); e.arg_host_buf = nullptr; }
    if (e.dspine2_host_stage) {
        if (e.dspine2_host_stage_bytes)
            explicit_bzero(e.dspine2_host_stage, e.dspine2_host_stage_bytes);
        report_cleanup(hipHostFree(e.dspine2_host_stage));
        e.dspine2_host_stage = nullptr;
        e.dspine2_host_stage_bytes = 0;
        e.dspine2_pkt_local_pin = nullptr;
        e.dspine2_merged_ids_pin = nullptr;
        e.dspine2_merged_vals_pin = nullptr;
        e.dspine2_step_ids_pin = nullptr;
        e.dspine2_compact_ids_pin = nullptr;
        e.dspine2_step_scores_pin = nullptr;
    }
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
        for (int p = 0; p < 2; ++p) {
            if (e.eng_wkv_peer_w[i][p]) {
                report_cleanup(hipFree(e.eng_wkv_peer_w[i][p]));
                e.eng_wkv_peer_w[i][p] = nullptr;
            }
            if (e.eng_wkv_peer_s[i][p]) {
                report_cleanup(hipFree(e.eng_wkv_peer_s[i][p]));
                e.eng_wkv_peer_s[i][p] = nullptr;
            }
        }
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
    if (w.dspine2) {
        if (w.dspine2->tail_gu_e_cache) report_cleanup(hipFree(w.dspine2->tail_gu_e_cache));
        if (w.dspine2->tail_gu_h) report_cleanup(hipFree(w.dspine2->tail_gu_h));
        if (w.dspine2->core_head_bal) report_cleanup(hipFree(w.dspine2->core_head_bal));
        if (w.dspine2->core_embed_rep) report_cleanup(hipFree(w.dspine2->core_embed_rep));
        if (w.dspine2->fp32_controls_dev) report_cleanup(hipFree(w.dspine2->fp32_controls_dev));
        w.dspine2.reset();
    }
    w.layers.clear();
    w.tensors.clear();
    w.vision_blocks.clear();
    return true;
}

static void *coherent_alloc(size_t bytes, void *);

static hm_engine_status_t init_lanes(Engine &e) {
    e.gather_buf = static_cast<uint8_t *>(coherent_alloc(kGatherBytes*(1+unsigned(e.pingpong)),nullptr));
    if (!e.gather_buf) return HM_ENGINE_E_HIP;
    if (e.dist_index) e.dist_idx_buf.assign(dist_idx::kHostScratchWords, 0u);
    if (!e.pingpong) return HM_ENGINE_OK;
    auto &b = *(e.lane_b = std::make_unique<Engine>());
    b.owner = &e;
    b.cfg = e.cfg;
    b.device_error = e.device_error;
    b.moe_coop_blocks = e.moe_coop_blocks;
    b.pair_qkv = e.pair_qkv;
    b.kv_unpack_reuse = e.kv_unpack_reuse;
    b.tier1_fusions = e.tier1_fusions;
    b.dist_index = e.dist_index;
    b.engram_allgather_embed = e.engram_allgather_embed;
    b.engram_allgather_min_rows = e.engram_allgather_min_rows;
    b.grouped_min = e.grouped_min;
    b.gather_buf = e.gather_buf+kGatherBytes;
    if (b.dist_index) b.dist_idx_buf.assign(dist_idx::kHostScratchWords, 0u);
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

static bool step_prof_event_create(void *, void **out) noexcept {
    hipEvent_t event = nullptr;
    if (hipEventCreate(&event) != hipSuccess || !event) return false;
    *out = event;
    return true;
}
static void step_prof_event_destroy(void *, void *event) noexcept {
    if (event) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(event)));
}
static bool step_prof_event_record(void *, void *event, void *stream) noexcept {
    return event && stream &&
           hipEventRecord(static_cast<hipEvent_t>(event), static_cast<hipStream_t>(stream)) ==
               hipSuccess;
}
static bool step_prof_event_sync(void *, void *event) noexcept {
    return event && hipEventSynchronize(static_cast<hipEvent_t>(event)) == hipSuccess;
}
static bool step_prof_event_elapsed(void *, void *start, void *end, float *out_ms) noexcept {
    if (!start || !end || !out_ms) return false;
    return hipEventElapsedTime(out_ms, static_cast<hipEvent_t>(start),
                               static_cast<hipEvent_t>(end)) == hipSuccess;
}
static uint64_t step_prof_clock_ns(void *) noexcept {
    using namespace std::chrono;
    return uint64_t(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}
static void emit_step_profile_lines(Engine &e, uint64_t step) {
    if (!e.prof) return;
    e.prof->emit_summary_to([](const char *line) { std::fputs(line, stderr); }, step, true);
}
static void maybe_emit_step_profile(Engine &e) {
    if (!e.prof || !e.prof->enabled() || !step_profile::should_emit(e.step_counter)) return;
    emit_step_profile_lines(e, e.step_counter);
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
    if (e.w.dspine2)
        for (auto &layer : e.w.dspine2->layers)
            if (!append(layer, kMtpExperts + 1)) return HM_ENGINE_E_LOAD;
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
    if (e.w.dspine2)
        for (auto &layer : e.w.dspine2->layers) {
            if (!layer.experts_u2.empty()) {
                layer.experts_u2_dev = u2;
                u2 += layer.experts_u2.size();
            }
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
    if (e.step_profile_opt) {
        const step_profile::EventOps ops{nullptr,
                                         &step_prof_event_create,
                                         &step_prof_event_destroy,
                                         &step_prof_event_record,
                                         &step_prof_event_sync,
                                         &step_prof_event_elapsed};
        try {
            e.prof = std::make_unique<step_profile::StepProfiler>();
        } catch (...) {
            return HM_ENGINE_E_CAPACITY;
        }
        if (!e.prof->init(ops, &step_prof_clock_ns, nullptr)) {
            e.prof.reset();
            return HM_ENGINE_E_HIP;
        }
    }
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
    if (e.spec_telemetry.enabled()) s->alloc_gen = e.next_alloc_gen++;
    if (e.w.has_ext_draft()) {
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
    /* Async-zero per-slot rings/draft state on arrival so recycled slots never
     * expose prior-tenant rows under YOCO late-layer skips or non-spec runs. */
    if ((e.window_ring &&
         hipMemsetAsync(e.window_ring + size_t(slot) * kSpecSnapWinBytes, 0,
                        kSpecSnapWinBytes, stream) != hipSuccess) ||
        (e.mtp_ring &&
         hipMemsetAsync(e.mtp_ring + size_t(slot) * kPrefixMtpBytes, 0,
                        kPrefixMtpBytes, stream) != hipSuccess) ||
        (e.dfly_window &&
         hipMemsetAsync(e.dfly_window + size_t(slot) * 3 * kWindow * kKVDim, 0,
                        kDflyWindowBytes, stream) != hipSuccess) ||
        (e.dfly_hidden &&
         hipMemsetAsync(e.dfly_hidden + size_t(slot) * kHidden, 0,
                        size_t(kHidden) * sizeof(uint16_t), stream) != hipSuccess) ||
        (e.dfly_picks &&
         hipMemsetAsync(e.dfly_picks + size_t(slot) * 3 * kIndexTopK, 0,
                        size_t(3) * kIndexTopK * sizeof(int32_t), stream) != hipSuccess))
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
    wipe_seq_state(s);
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

static hm_engine_status_t exchange_wkv_tensor(Engine &e, const uint8_t *local_dev,
                                              size_t total_bytes, uint8_t *peer_dst[2]) {
    auto stream = static_cast<hipStream_t>(e.stream);
    const uint32_t me = e.cfg.rank;
    const uint32_t n_chunks = engram_ag::wkv_chunk_count(total_bytes, engram_ag::kWkvChunkBytes);
    if (!n_chunks) return HM_ENGINE_E_INVALID;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        engram_ag::ChunkSlice slice{};
        if (!engram_ag::wkv_chunk_slice(total_bytes, c, engram_ag::kWkvChunkBytes,
                                        kGatherBytes, slice))
            return HM_ENGINE_E_PROTOCOL;
        if (hipMemcpyAsync(e.gather_buf + size_t(me) * slice.len, local_dev + slice.offset,
                           slice.len, hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        auto st = gather_engram_wkv_chunk(e, slice.len);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t p = 0; p < 2u; ++p) {
            const uint32_t r = engram_ag::peer_rank_from_slot(me, p);
            if (r >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
            if (hipMemcpyAsync(peer_dst[p] + slice.offset, e.gather_buf + size_t(r) * slice.len,
                               slice.len, hipMemcpyDeviceToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
    }
    return hipStreamSynchronize(stream) == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

static hm_engine_status_t setup_engram_wkv_peers(Engine &e) {
    if (!e.engram_allgather_embed) return HM_ENGINE_OK;
    if (e.cfg.world_size != HM_RDMA_WORLD_SIZE || e.cfg.rank >= HM_RDMA_WORLD_SIZE ||
        e.w.layers.size() <= size_t(kEngramLayers[1]))
        return HM_ENGINE_E_INVALID;
    if (!e.gather_buf || !e.eng_embed_all || !e.eng_partial_f32 ||
        (e.lane_b && (!e.lane_b->gather_buf || !e.lane_b->eng_embed_all ||
                      !e.lane_b->eng_partial_f32)))
        return HM_ENGINE_E_HIP;
    for (unsigned li = 0; li < engram_ag::kLayers; ++li) {
        const auto &L = e.w.layers[kEngramLayers[li]];
        if (!L.has_engram || !L.engram_wkv.ptr || !L.engram_wkv_scale.ptr ||
            L.engram_wkv.dtype != DType::F8 || L.engram_wkv.rows != engram_ag::kKvDim ||
            L.engram_wkv.cols != engram_ag::kEmbedDim ||
            L.engram_wkv.bytes != engram_ag::kWkvWeightBytes ||
            L.engram_wkv_scale.dtype != DType::E8M0 ||
            L.engram_wkv_scale.rows != engram_ag::kScaleRows ||
            L.engram_wkv_scale.cols != engram_ag::kScaleCols ||
            L.engram_wkv_scale.bytes != engram_ag::kWkvScaleBytes)
            return HM_ENGINE_E_LOAD;
        for (unsigned p = 0; p < 2u; ++p) {
            void *pw = nullptr, *ps = nullptr;
            if (hipMalloc(&pw, engram_ag::kWkvWeightBytes) != hipSuccess ||
                hipMalloc(&ps, engram_ag::kWkvScaleBytes) != hipSuccess) {
                if (pw) report_cleanup(hipFree(pw));
                if (ps) report_cleanup(hipFree(ps));
                return HM_ENGINE_E_HIP;
            }
            e.eng_wkv_peer_w[li][p] = static_cast<uint8_t *>(pw);
            e.eng_wkv_peer_s[li][p] = static_cast<uint8_t *>(ps);
        }
        auto st = exchange_wkv_tensor(e, L.engram_wkv.ptr, engram_ag::kWkvWeightBytes,
                                      e.eng_wkv_peer_w[li]);
        if (st != HM_ENGINE_OK) return st;
        st = exchange_wkv_tensor(e, L.engram_wkv_scale.ptr, engram_ag::kWkvScaleBytes,
                                 e.eng_wkv_peer_s[li]);
        if (st != HM_ENGINE_OK) return st;
    }
    return HM_ENGINE_OK;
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
    uint32_t yoco = 1, pair = 1, cp = 0, tier1 = 0, mr_ffn = 0, dist_idx_opt = 0;
    uint32_t eng_ag = 0, eng_ag_min = engram_ag::kDefaultMinRows;
    bool step_profile_on = false;
    if (!step_profile::parse_env_flag(std::getenv("HALOMESH_STEP_PROFILE"), step_profile_on))
        return false;
    bool spec_telemetry_on = false;
    int spec_telemetry_fd = -1;
    if (!spec_telem::parse_output_config(std::getenv("HALOMESH_SPEC_TELEMETRY"),
                                         std::getenv("HALOMESH_SPEC_TELEMETRY_FD"),
                                         e.cfg.rank == 0u, spec_telemetry_on,
                                         spec_telemetry_fd))
        return false;
    if (!number("HALOMESH_PREFIX_PRELOAD_MAX_FILES",e.preload_files,0,kPrefixSlots) ||
        !number("HALOMESH_VISION_WMMA_ATTN",e.vision_wmma,0,1) ||
        !number("HALOMESH_VISION_SLICE_LAYERS",e.vision_slice,0,32) ||
        !number("HALOMESH_VISION_CACHE_SLOTS",e.vision_cache.capacity,0,64) ||
        !number("HALOMESH_KV_UNPACK_REUSE", e.kv_unpack_reuse, 0, 1) ||
        !number("HALOMESH_YOCO_SKIP", yoco, 0, 1) ||
        !number("HALOMESH_V16_PAIR_QKV", pair, 0, 1) ||
        !number("HALOMESH_CP_GRAPH", cp, 0, 1) ||
        !number("HALOMESH_TIER1_FUSIONS", tier1, 0, 1) ||
        !number("HALOMESH_DIST_INDEX", dist_idx_opt, 0, 1) ||
        !number("HALOMESH_ENGRAM_ALLGATHER_EMBED", eng_ag, 0, 1) ||
        !number("HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS", eng_ag_min, 1, kMaxRows) ||
        !number("HALOMESH_RDMA_ZEROCOPY", zero, 0, 1) ||
        !number("HALOMESH_GPU_SPIN_SYNC", spin, 0, 1) ||
        !number("HALOMESH_HIP_GRAPHS", graphs, 0, 1) ||
        !parse_mr_ffn_mode(std::getenv("HALOMESH_MULTIRUN_FFN_GRAPHS"), mr_ffn) ||
        !dspine2_save_batch::parse_bool_flag(std::getenv("HALOMESH_DECODE_TELEMETRY"),
                                             e.decode_telemetry) ||
        !number("HALOMESH_BATCH_SPEC_ADAPTIVE", adaptive, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG", ping, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG_MIN", e.pingpong_min, 1, kMaxRows) ||
        !number("HALOMESH_MOE_GROUPED_MIN_M", e.grouped_min, 17, kMoeGroupedMaxRows) ||
        !number("HALOMESH_DSPARK_K", e.dspark_k, 1, kMtpBlock) ||
        !number("HALOMESH_DSPINE2_K", e.dspine2_k, 1, kDspine2Block) ||
        !number("HALOMESH_SPEC_MAX_ACTIVE", e.spec_max_active, 1, kSpecSlots) ||
        !number("HALOMESH_SPEC_MULTI_K", e.spec_multi_k, 0, kMaxDraftBlock) ||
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
    if (const char *value = std::getenv("HALOMESH_DSPINE2_MIN_CUM_PROB")) {
        const auto *end = value + std::strlen(value);
        if (value == end || value[0] == '-') return false;
        auto r = std::from_chars(value, end, e.dspine2_min_cum_prob);
        if (r.ec != std::errc{} || r.ptr != end || !std::isfinite(e.dspine2_min_cum_prob) ||
            !(e.dspine2_min_cum_prob >= 0.f && e.dspine2_min_cum_prob <= 1.f))
            return false;
        if (e.dspine2_min_cum_prob == 0.f) e.dspine2_min_cum_prob = 0.f;
    }
    if (!dspine2_save_batch::parse_bool_flag(std::getenv("HALOMESH_DSPINE2_BATCH_SAVE"),
                                             e.dspine2_batch_save))
        return false;
    if (tier1 && (!HM_TIER1_EAGER_FUSIONS || cp)) return false;
    e.yoco_skip = yoco;
    e.pair_qkv = pair;
    e.cp_graph = cp;
    e.tier1_fusions = tier1;
    e.dist_index = dist_idx_opt;
    e.engram_allgather_embed = eng_ag;
    e.engram_allgather_min_rows = eng_ag_min;
    e.hip_graphs = graphs;
    e.multirun_ffn_graphs = mr_ffn;
    e.adaptive = adaptive;
    e.gpu_spin_sync = spin;
    e.rdma_zero_copy = zero;
    e.pingpong = ping;
    e.step_profile_opt = step_profile_on;
    if (full) e.shortlist = 0;
    const uint64_t telemetry_entropy =
        e.boot_ns ^ (uint64_t(reinterpret_cast<uintptr_t>(&e)) * 0x9e3779b97f4a7c15ULL);
    e.next_alloc_gen = 1;
    const bool telemetry_rank0 = spec_telemetry_on && e.cfg.rank == 0u;
    if (!e.spec_telemetry.configure(telemetry_rank0,
                                    telemetry_rank0
                                        ? spec_telem::anonymous_run_id(telemetry_entropy)
                                        : 0u))
        return false;
    if (telemetry_rank0 && !e.spec_telemetry.start_output_fd(spec_telemetry_fd)) {
        e.spec_telemetry.configure(false, 0u);
        return false;
    }
    return true;
}

static uint32_t fabric_preflight_mode(const Engine &e) {
    return uint32_t(bool(e.w.dfly)) | (uint32_t(bool(e.w.dspine2)) << 1) |
           (uint32_t(e.w.tensors.count("vision.patch_embed.proj.weight") != 0) << 2) |
           (uint32_t(e.engram_allgather_embed) << 3) |
           (7u << 16); /* Stage-3 rev 7: versioned kCmdRevoke admin scrub protocol */
}

static uint32_t fabric_readiness_signature(const Engine &e) {
    uint32_t dspine2_prob_bits = 0;
    std::memcpy(&dspine2_prob_bits, &e.dspine2_min_cum_prob, sizeof(dspine2_prob_bits));
    uint32_t signature = uint32_t(bool(e.w.dfly)) | (uint32_t(bool(e.w.dspine2)) << 1);
    for (uint32_t opt : {kPlanMagic, kCmdPurge, kCmdRevoke, kRevokeVersion,
                         kCmdVisionSlice, kCmdVisionCancel,
                         unsigned(std::getenv("HALOMESH_PREFIX_SNAPSHOT_DIR") != nullptr),
                         e.preload_files, uint32_t(e.preload_bytes), uint32_t(e.preload_bytes>>32),
                         e.kv_unpack_reuse, uint32_t(e.yoco_skip), uint32_t(e.pair_qkv),
                         uint32_t(e.cp_graph), uint32_t(e.tier1_fusions), uint32_t(e.dist_index),
                         uint32_t(e.engram_allgather_embed), e.engram_allgather_min_rows, kInlinePicks,
                         e.suffix_limit, e.suffix_min, e.dspark_k, e.dspine2_k, dspine2_prob_bits,
                         uint32_t(e.dspine2_batch_save),
                         e.spec_max_active, e.spec_multi_k, e.shortlist,
                         e.kv_page_slot_count, e.dfly_kv_page_cap, e.grouped_min, e.pingpong_min,
                         kSpecSlots, kSpecBatchRows, uint32_t(e.hip_graphs),
                         uint32_t(e.multirun_ffn_graphs), uint32_t(e.adaptive),
                         uint32_t(e.pingpong), uint32_t(e.rdma_zero_copy), uint32_t(e.gpu_spin_sync)})
        signature = (signature ^ opt) * 16777619u;
    return signature;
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
    // Keep device_error in cached VRAM (MTYPE_NC); mirror errors into a separate
    // cache line inside the already-allocated coherent page.
    e.device_error_mirror = reinterpret_cast<uint32_t *>(
        reinterpret_cast<uint8_t *>(e.gpu_sync_flag) + 64);
    __atomic_store_n(e.device_error_mirror, 0u, __ATOMIC_RELEASE);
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
    for (unsigned i = 0; i < rc.slots; ++i) {
        if (!e.slot_consumed[i]) {
            hipEvent_t ev = nullptr;
            if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess)
                return HM_ENGINE_E_HIP;
            e.slot_consumed[i] = ev;
        }
        e.slot_consume_gen[i] = 0;
    }
    e.consume_gen = e.retired_consume_gen = 0;
    e.last_acquired_slot = UINT32_MAX;
    if (e.cp_graph) {
        if (!e.hip_graphs || !e.rdma_zero_copy || rc.slots < 2 || !replicated_decode(e.w))
            return HM_ENGINE_E_INVALID;
        e.cp = std::make_unique<CpProgram>();
        auto status = e.cp->init();
        if (status != HM_ENGINE_OK) return status;
    } else if (e.hip_graphs) {
        e.graphs.resize(std::size(kDecodeRows)*2*kLayers*rc.slots);
        e.long_attn_graphs.resize(std::size(kDecodeRows)*kLayers*rc.slots);
        if (e.multirun_ffn_graphs) {
            if (e.mr_ffn_epoch == UINT64_MAX) return HM_ENGINE_E_PROTOCOL;
            const MrFfnMode mr_mode = e.multirun_ffn_graphs == 2u ? MrFfnMode::RowKeyed
                                                                 : MrFfnMode::Legacy;
            e.mr_ffn_graphs = std::make_unique<MrFfnTable<DecodeGraph>>(
                MrFfnEpoch{++e.mr_ffn_epoch, rc.slots}, mr_mode);
            if (!e.mr_ffn_graphs->enabled()) return HM_ENGINE_E_INVALID;
        }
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
    /* Verify drafter/vision topology agrees across all 3 ranks before drafter-specific collectives. */
    {
        hm_rdma_inline_exchange_t ex{};
        const uint32_t mode_bits = fabric_preflight_mode(e);
        uint32_t pre[2] = {kCmdReady, mode_bits};
        ex.length = sizeof(pre);
        std::memcpy(ex.local, pre, sizeof(pre));
        st = exchange_inline(e, ex, 30000000000ULL);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr, "halomesh_runtime: preflight barrier failed: %d\n", int(st));
            return st;
        }
        for (int p = 0; p < 2; ++p) {
            uint32_t peer[2]{};
            std::memcpy(peer, ex.peer[p], sizeof(peer));
            if (peer[0] != kCmdReady || peer[1] != mode_bits) return HM_ENGINE_E_PROTOCOL;
        }
    }
    st = fill_gate_biases(e);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: fill_gate_biases failed: %d rdma_health=%d\n",
                     int(st), int(hm_rdma_engine_health(e.fabric.rdma)));
        return st;
    }
    if (e.w.dspine2) {
        st = dspine2_init_caches(e);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr, "halomesh_runtime: dspine2_init_caches failed: %d\n", int(st));
            return st;
        }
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
    st = setup_engram_wkv_peers(e);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "halomesh_runtime: setup_engram_wkv_peers failed: %d\n", int(st));
        return st;
    }
    /* Startup readiness barrier: verify all 3 ranks completed setup with matching QPs and geometry. */
    {
        hm_rdma_inline_exchange_t ex{};
        const uint32_t signature = fabric_readiness_signature(e);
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

bool engine_release_fabric(Engine &e) {
    if (e.hb_started) {
        e.hb_stop.store(true, std::memory_order_release);
        if (e.hb_thread.joinable()) e.hb_thread.join();
        e.hb_started = false;
    }
    if (e.cfg.rank == 0 && e.fabric_ready && !e.fabric_fatal && e.fabric.connected) {
        std::lock_guard<std::mutex> lk(e.fabric_mu);
        (void)exchange_cmd(e, kCmdShutdown, 0, 0, nullptr, nullptr, nullptr);
    }
    const bool drained = workspace_free(e);
    // A terminal drain that throws is not a completed capture: the verdict stays
    // drain_ok=false and the final publish below still happens, so the terminal
    // state is never lost because the drain itself failed.
    try {
        e.spec_telemetry.emit_drain_queued(e.step_counter, drained);
    } catch (...) {
    }
    e.spec_telemetry.stop_output();
    e.spec_telemetry.scrub_sensitive();
    if (!drained) {
        // A live prefill worker still references Engine and RDMA; keep both
        // allocations alive for the worker to observe cancellation and finish.
        return false;
    }
    if (e.fabric.rdma) {
        hm_rdma_engine_destroy(e.fabric.rdma);
        e.fabric.rdma = nullptr;
    }
    e.fabric.connected = false;
    e.fabric_ready = false;
    return true;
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
                                           sm.token_count > kMaxDraftBlock+1))) {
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
    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    bool batch_verify = false;
    for (unsigned i = 0; i < batch.n_slots; ++i) {
        auto &slot = batch.slots[i];
        if (slot.total_prompt_tokens > HM_CONTEXT_MAX ||
            (slot.late_flags & ~HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS)) return HM_ENGINE_E_PROTOCOL;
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
    for (uint32_t si = 0; si < batch.n_slots; ++si) {
        const hm_step_slot_t &slot = batch.slots[si];
        for (unsigned j = 0; j < si; ++j)
            if (batch.slots[j].seq_id == slot.seq_id) return HM_ENGINE_E_PROTOCOL;
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.kind = slot.kind;
        meta.flags = slot.flags;
        meta.total_prompt_tokens = slot.total_prompt_tokens;
        meta.late_flags = slot.late_flags;
        if (auto it = e.seeds.find(slot.seq_id); e.suffix_limit && it != e.seeds.end())
            meta.draft_source = it->second.source;
        if (slot.kind == 3) {
            meta.pos = slot.pos;
            auto &stage = e.vision_stage;
            if (stage.cursor && stage.seq_id == slot.seq_id) {
                auto st = stage.next == kVisionLayers ? HM_ENGINE_OK :
                    vision_command(e,kCmdVisionCancel,stage.next,0);
                if (scrub_vision(e,0,true) != hipSuccess) {
                    e.fabric_fatal = true;
                    return HM_ENGINE_E_HIP;
                }
                if (st != HM_ENGINE_OK) return st;
            }
            if (auto pi = e.pending_images.find(slot.seq_id); pi != e.pending_images.end()) {
                wipe_images_vec(pi->second);
                e.pending_images.erase(pi);
            }
            if (auto ps = e.pending_sp.find(slot.seq_id); ps != e.pending_sp.end()) {
                explicit_bzero(&ps->second, sizeof(ps->second));
                e.pending_sp.erase(ps);
            }
            if (auto sd = e.seeds.find(slot.seq_id); sd != e.seeds.end()) {
                scrub_host_vec(sd->second.tokens, false);
                e.seeds.erase(sd);
            }
            if (auto pp = e.pending_prefix.find(slot.seq_id); pp != e.pending_prefix.end()) {
                explicit_bzero(&pp->second, sizeof(pp->second));
                e.pending_prefix.erase(pp);
            }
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
        if (s->pruned_target &&
            (slot.kind != 1 || slot.total_prompt_tokens != s->pruned_target ||
             !(slot.late_flags & HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS) ||
             slot.pos != s->processed || batch.n_slots != 1)) return HM_ENGINE_E_PROTOCOL;
        auto pending = e.pending_prefix.find(slot.seq_id);
        if (pending != e.pending_prefix.end()) {
            if (slot.kind != 1 || !(slot.flags & 2u) || s->processed || !s->images.empty())
                return HM_ENGINE_E_PROTOCOL;
            meta.prefix = pending->second;
            if (!meta.prefix.valid() || (meta.total_prompt_tokens && meta.prefix.target > meta.total_prompt_tokens))
                return HM_ENGINE_E_PROTOCOL;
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
        // Parked history includes the final emitted token. KV ends just before it.
        const bool parked = slot.kind == 1 && s->emitted && s->history.end == start_pos+1;
        const bool replay = parked && slot.pos == s->history.end;
        if (parked && !replay && (slot.pos != start_pos ||
            tokens[slot.token_offset] != s->history.at(start_pos))) return HM_ENGINE_E_PROTOCOL;
        if (uint64_t(start_pos)+replay+slot.token_count > HM_CONTEXT_MAX) return HM_ENGINE_E_CAPACITY;
        if (slot.kind == 1 && meta.total_prompt_tokens) {
            uint64_t end = uint64_t(start_pos)+slot.token_count+replay;
            if (end > meta.total_prompt_tokens ||
                (meta.late_flags && (slot.flags & 4u) && end != meta.total_prompt_tokens))
                return HM_ENGINE_E_PROTOCOL;
        }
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
            if (tok == kImageToken && s->pruned_target) return HM_ENGINE_E_PROTOCOL;
            if (tok == kImageToken && (meta.prefix.target || s->prefix_end)) return HM_ENGINE_E_INVALID;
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
    for (unsigned i = 0; i < plan.slots.size(); ++i) {
        const auto &slot = plan.slots[i];
        if (!slot.kind) e.seeds.erase(slot.seq_id);
        if (consumed_images[i]) e.seqs.at(slot.seq_id)->next_image += consumed_images[i];
    }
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

// Telemetry state of one step. The scope below finalizes it exactly once on
// every exit, including unwind, while step_mu is still held: an exception from a
// client callback, a snapshot publish or a periodic emit must never erase an
// attempted step, the commits it already made or the delivery it already did.
struct StepTelemetryState {
    bool on = false;
    bool begun = false;
    bool finalized = false;
    bool profile_closed = false;
    uint64_t end_ns = 0;
    int status = -1;
};

struct StepLock {
    Engine &e;
    StepTelemetryState &ts;
    std::unique_lock<std::mutex> lk;
    StepLock(Engine &eng, StepTelemetryState &s) : e(eng), ts(s), lk(eng.step_mu) {}
    StepLock(const StepLock &) = delete;
    StepLock &operator=(const StepLock &) = delete;
    ~StepLock() {
        if (!ts.begun || ts.finalized) return;
        // Unwind path: record the step once, keep the first known status, and
        // drop any pending profile publication. This runs before the mutex is
        // released, so the finalize is still under step_mu. Never throws: a
        // destructor that throws during unwinding would terminate the process.
        try {
            if (ts.on && !ts.end_ns) ts.end_ns = spec_telem::now_ns();
            if (ts.on)
                e.spec_telemetry.finalize_step_queued(
                    e.step_counter,
                    ts.status >= 0 ? ts.status : int(HM_ENGINE_E_CAPACITY), ts.end_ns);
            if (!ts.profile_closed) step_profile::finish_publication(step_prof(e), false);
        } catch (...) {
        }
    }
};

hm_engine_status_t run_step(Engine &e, const hm_step_batch_t &batch, hm_token_cb_t cb, void *ctx) {
    if (!e.fabric_ready || e.fabric_fatal) return HM_ENGINE_E_RDMA;
    if (e.cfg.rank != 0) return HM_ENGINE_E_PROTOCOL;
    // Hold step_mu for engine state while leaving fabric_mu unlocked during step_plan_build
    // (which runs rank-0 JPEG decode + ViT) so hb_thread keeps workers alive.
    StepTelemetryState ts;
    StepLock slk(e, ts);
    if (e.fabric_fatal) return HM_ENGINE_E_RDMA;
    const bool telemetry_on = e.spec_telemetry.enabled();
    ts.on = telemetry_on;
    e.spec_telemetry.begin_step();
    ts.begun = true;
    auto stamp_end = [&]() {
        if (telemetry_on && !ts.end_ns) ts.end_ns = spec_telem::now_ns();
    };
    // Finalize the step exactly once. The first known status wins: a later
    // throw must not rewrite an outcome that already happened.
    auto finish_telemetry = [&](int status) {
        if (ts.finalized) return;
        ts.finalized = true;
        ts.status = status;
        if (!telemetry_on) return;
        if (!ts.end_ns) ts.end_ns = spec_telem::now_ns();
        e.spec_telemetry.finalize_step_queued(e.step_counter, status, ts.end_ns);
    };
    auto fail = [&](hm_engine_status_t status) {
        finish_telemetry(int(status));
        return status;
    };
    auto &plan = e.plan;
    hm_engine_status_t st = step_plan_build(e, batch, plan);
    if (st != HM_ENGINE_OK) {
        stamp_end();
        std::fprintf(stderr, "halomesh_runtime: step_plan_build failed: %d step=%llu\n", int(st),
                     static_cast<unsigned long long>(batch.step_id));
        return fail(st);
    }
    hm_engine_status_t out_st = HM_ENGINE_OK;
    {
        std::lock_guard<std::mutex> flk(e.fabric_mu);
        if (e.fabric_fatal) {
            out_st = HM_ENGINE_E_RDMA;
            ts.status = int(out_st);
            stamp_end();
        } else {
            st = step_plan_broadcast(e, plan, true);
            if (st != HM_ENGINE_OK) {
                e.fabric_fatal = true;
                out_st = st;
                ts.status = int(out_st);
                stamp_end();
                std::fprintf(stderr, "halomesh_runtime: step_plan_broadcast failed: %d step=%llu\n",
                             int(st), static_cast<unsigned long long>(batch.step_id));
            } else {
                st = execute_and_clear_images(e, plan, cb, ctx);
                if (st == HM_ENGINE_OK) st = snapshot_publish(e);
                if (st != HM_ENGINE_OK) {
                    e.fabric_fatal = true;
                    out_st = st;
                    ts.status = int(out_st);
                    stamp_end();
                    step_profile::finish_publication(step_prof(e), false);
                    ts.profile_closed = true;
                    std::fprintf(stderr,
                                 "halomesh_runtime: forward_execute failed: %d step=%llu hip_last=%d\n",
                                 int(st), static_cast<unsigned long long>(batch.step_id),
                                 int(hipPeekAtLastError()));
                } else {
                    e.last_step_id = batch.step_id;
                    ++e.step_counter;
                    stamp_end();
                    step_profile::finish_publication(step_prof(e), true);
                    ts.profile_closed = true;
                    if (e.decode_telemetry && (e.step_counter % 256u) == 0u)
                        emit_mr_ffn_telemetry(e);
                }
            }
        }
    }
    if (out_st != HM_ENGINE_OK) return fail(out_st);
    finish_telemetry(int(HM_ENGINE_OK));
    if (telemetry_on) e.spec_telemetry.maybe_emit_periodic_queued(e.step_counter);
    maybe_emit_step_profile(e);
    return HM_ENGINE_OK;
}

static hm_engine_status_t exchange_scrub_vote(Engine &e, hm_rdma_inline_exchange_t &ex) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    // Admin barrier uses the existing 5 s command liveness timeout, not the
    // 30 s payload collective timeout, so one silent rank cannot stall peers
    // for 30 s. A busy-in_flight rank still posts its failure status.
    const hm_transport_status_t tst =
        hm_rdma_engine_scrub_exchange(e.fabric.rdma, &ex, kCmdTimeoutNs);
    if (tst != HM_TRANSPORT_OK) return HM_ENGINE_E_RDMA;
    return HM_ENGINE_OK;
}

static hm_engine_status_t merge_purge_status(hm_engine_status_t cur, hm_engine_status_t next) {
    if (next == HM_ENGINE_OK) return cur;
    auto rank = [](hm_engine_status_t st) -> int {
        switch (st) {
        case HM_ENGINE_OK: return 0;
        case HM_ENGINE_E_PROTOCOL: return 1;
        case HM_ENGINE_E_INVALID: return 2;
        case HM_ENGINE_E_LOAD: return 3;
        case HM_ENGINE_E_HIP: return 4;
        case HM_ENGINE_E_RDMA: return 5;
        default: return 3;
        }
    };
    return rank(next) > rank(cur) ? next : cur;
}

// Run between steps, in the same slot order on every rank. Even an I/O
// failure participates in the acknowledgement so a peer cannot serve stale data.
static hm_engine_status_t purge_rank(Engine &e, uint64_t scope, ScopeOp op) {
    // Disable multi-run FFN graph admission immediately; a failed purge must never re-enable it.
    if (e.mr_ffn_graphs) e.mr_ffn_graphs->disable_admission();
    const bool strict = op == ScopeOp::Revoke;
    hm_engine_status_t local_st = HM_ENGINE_OK;
    const bool worker_idle =
        e.worker.state.load(std::memory_order_acquire) == Engine::PrefillWorker::Idle;
    const bool cp_idle = !e.cp_capture();
    const bool can_touch_gpu = !strict || (worker_idle && cp_idle);
    if (!can_touch_gpu)
        local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
    bool lane_b_synced = true;
    if (can_touch_gpu && e.lane_b && e.lane_b->stream) {
        if (hipStreamSynchronize(static_cast<hipStream_t>(e.lane_b->stream)) != hipSuccess) {
            lane_b_synced = false;
            local_st = merge_purge_status(local_st, HM_ENGINE_E_HIP);
        }
    }
    bool snapshot_drained = true;
    try {
        const hm_engine_status_t snst = snapshot_purge_drain(e, scope);
        if (snst != HM_ENGINE_OK) snapshot_drained = false;
        local_st = merge_purge_status(local_st, snst);
    } catch (...) {
        snapshot_drained = false;
        local_st = merge_purge_status(local_st, HM_ENGINE_E_LOAD);
    }
    bool preserve_vision_stage = false;
    unsigned live_img_rows = 0;
    if (strict && e.vision_stage.cursor != 0) {
        const uint32_t sid = e.vision_stage.seq_id;
        const std::vector<ImageStore> *stage_imgs = nullptr;
        bool stage_owner_ok = true;
        if (auto sit = e.seqs.find(sid); sit != e.seqs.end()) {
            if (!sit->second || sit->second->prefix.scope == scope) stage_owner_ok = false;
            else stage_imgs = &sit->second->images;
        } else if (auto pit = e.pending_images.find(sid); pit != e.pending_images.end()) {
            stage_imgs = &pit->second;
        }
        bool all_unrelated = stage_owner_ok && stage_imgs != nullptr && !stage_imgs->empty();
        if (all_unrelated) {
            for (const auto &img : *stage_imgs) {
                if (!img.scope_hash || img.scope_hash == scope) {
                    all_unrelated = false;
                    break;
                }
            }
        }
        if (all_unrelated && e.vision_stage.next <= kVisionLayers) {
            if (e.vision_stage.next == kVisionLayers) {
                if (e.vision_stage.h > 0 && e.vision_stage.w > 0 &&
                    uint64_t(e.vision_stage.h) * uint64_t(e.vision_stage.w) <= 1024u) {
                    preserve_vision_stage = true;
                    live_img_rows = unsigned(e.vision_stage.h * e.vision_stage.w);
                } else {
                    local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
                }
            } else {
                preserve_vision_stage = true;
            }
        } else {
            local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
        }
    }
    if (can_touch_gpu && snapshot_drained) {
        auto vst = scrub_vision(e, scope, false, strict, preserve_vision_stage,
                                live_img_rows, lane_b_synced);
        if (vst != hipSuccess) {
            local_st = merge_purge_status(
                local_st, vst == hipErrorInvalidValue ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_E_HIP);
        }
    } else {
        // Active prefill or unquiesced snapshot DMA: invalidate scope without
        // queueing GPU memsets against live buffers.
        e.vision_cache.record_revoke(scope);
        if (!preserve_vision_stage) e.vision_stage = {};
    }
    auto matches = [&](const auto &images) {
        return std::any_of(images.begin(), images.end(),
                           [&](const ImageStore &img) { return img.scope_hash == scope; });
    };
    auto clear_side_maps = [&](uint32_t seq_id) {
        auto sit = e.seeds.find(seq_id);
        if (sit != e.seeds.end()) {
            scrub_host_vec(sit->second.tokens, false);
            e.seeds.erase(sit);
        }
        if (auto pit = e.pending_sp.find(seq_id); pit != e.pending_sp.end()) {
            explicit_bzero(&pit->second, sizeof(pit->second));
            e.pending_sp.erase(pit);
        }
    };
    for (auto it = e.pending_images.begin(); it != e.pending_images.end();) {
        if (matches(it->second)) {
            if (strict) local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
            clear_side_maps(it->first);
            wipe_images_vec(it->second);
            it = e.pending_images.erase(it);
        } else {
            ++it;
        }
    }
    for (auto &[id,seq] : e.seqs) {
        if (!seq) {
            local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
            continue;
        }
        if (!matches(seq->images)) continue;
        // Purge allows live multimodal invalidation; Revoke requires
        // cancel-before-revoke and fails closed without corrupting live pages.
        if (strict) local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
        wipe_images_vec(seq->images);
        seq->next_image = 0;
    }
    bool main_stream_synced = false;
    try {
        local_st = merge_purge_status(
            local_st,
            purge_prefixes(e, scope, op, lane_b_synced, live_img_rows, snapshot_drained,
                           &main_stream_synced));
    } catch (...) {
        local_st = merge_purge_status(local_st, HM_ENGINE_E_LOAD);
    }
    if (e.mr_ffn_graphs) {
        const bool can_retire = can_touch_gpu && snapshot_drained && lane_b_synced;
        bool synced = main_stream_synced;
        const bool has_execs = e.mr_ffn_graphs->executable_count() > 0;
        if (can_retire && !synced && has_execs) {
            if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) == hipSuccess)
                synced = true;
            else
                local_st = merge_purge_status(local_st, HM_ENGINE_E_HIP);
        }
        if (can_retire && (synced || !has_execs)) {
            if (e.mr_ffn_epoch == UINT64_MAX) {
                local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
            } else {
                const uint64_t next_epoch = e.mr_ffn_epoch + 1u;
                const bool ok = e.mr_ffn_graphs->invalidate_after_fence(
                    MrFfnEpoch{next_epoch, e.fabric_slots},
                    [](DecodeGraph &g) { return g.reset_checked() == HM_ENGINE_OK; });
                if (ok) {
                    e.mr_ffn_epoch = next_epoch;
                    if (local_st != HM_ENGINE_OK) e.mr_ffn_graphs->disable_admission();
                } else {
                    local_st = merge_purge_status(local_st, HM_ENGINE_E_HIP);
                }
            }
        }
    }
    try {
        if (e.snapshot_files && !e.snapshot_files->purge(scope))
            local_st = merge_purge_status(local_st, HM_ENGINE_E_LOAD);
    } catch (...) {
        local_st = merge_purge_status(local_st, HM_ENGINE_E_LOAD);
    }
    if (!strict) {
        const bool ok = local_st == HM_ENGINE_OK;
        if (e.fabric.connected && !e.fabric_fatal) {
            hm_rdma_inline_exchange_t ex{};
            ex.length = 12;
            std::memcpy(ex.local, &scope, sizeof(scope));
            ex.local[8] = uint8_t(ok);
            auto st = exchange_inline(e, ex, 30000000000ULL);
            bool match = true;
            if (st == HM_ENGINE_OK) {
                for (auto &peer : ex.peer)
                    if (std::memcmp(peer, ex.local, ex.length)) match = false;
            }
            explicit_bzero(&ex, sizeof(ex));
            if (st != HM_ENGINE_OK) return st;
            if (!match) return HM_ENGINE_E_PROTOCOL;
        }
        const bool need_fabric = e.cfg.world_size > 1;
        if (e.fabric_fatal || (need_fabric && (!e.fabric.connected || !e.fabric_ready))) {
            if (need_fabric) e.fabric_fatal = true;
            return HM_ENGINE_E_RDMA;
        }
        if (ok) return HM_ENGINE_OK;
        return local_st == HM_ENGINE_E_PROTOCOL ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_E_LOAD;
    }

    // Strict two-phase transport scrub + terminal acknowledgement:
    //   1) Both GPU streams fenced -> hm_rdma_engine_scrub_begin(rdma, 12) clears
    //      dirty pools, scratch, inline_tx, and the previous inline parity while
    //      preserving early peer Round-1 votes in the next parity.
    //   2) Round 1 (phase=1): all-to-all barrier (12 B) after scrub_begin.
    //   3) hm_rdma_engine_scrub_finish(rdma) clears the consumed Round-1 parity +
    //      inline_tx while any early peer Round-2 ACK writes only the other parity.
    //   4) Round 2 (phase=2): strict terminal ACK (12 B) AFTER actual clearing so
    //      Rank 0 observes any peer scrub_finish failure before returning OK.
    auto map_tr_err = [](hm_transport_status_t st) {
        return (st == HM_TRANSPORT_E_BUSY || st == HM_TRANSPORT_E_RDMA_PROTOCOL)
                   ? HM_ENGINE_E_PROTOCOL
                   : HM_ENGINE_E_RDMA;
    };
    bool transport_begun = false;
    if (!can_touch_gpu || !lane_b_synced || !main_stream_synced) {
        local_st = merge_purge_status(
            local_st, !can_touch_gpu ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_E_HIP);
    } else if (!e.fabric.connected || !e.fabric.rdma || e.fabric_fatal) {
        local_st = merge_purge_status(local_st, HM_ENGINE_E_RDMA);
    } else {
        const hm_transport_status_t bst =
            hm_rdma_engine_scrub_begin(e.fabric.rdma, kRevokeAckBytes);
        if (bst == HM_TRANSPORT_OK) transport_begun = true;
        else local_st = merge_purge_status(local_st, map_tr_err(bst));
    }

    if (e.fabric.connected && !e.fabric_fatal) {
        auto merge_vote = [&](hm_rdma_inline_exchange_t &ex) {
            if (ex.local[8] != uint8_t(ex.local[10] == uint8_t(HM_ENGINE_OK)))
                local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
            for (auto &peer : ex.peer) {
                if (std::memcmp(peer, ex.local, 8) ||
                    peer[9] != ex.local[9] || peer[11] != ex.local[11] ||
                    peer[8] != uint8_t(peer[10] == uint8_t(HM_ENGINE_OK))) {
                    local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
                    continue;
                }
                const auto pst = hm_engine_status_t(peer[10]);
                if (pst != HM_ENGINE_OK && pst != HM_ENGINE_E_PROTOCOL &&
                    pst != HM_ENGINE_E_INVALID && pst != HM_ENGINE_E_LOAD &&
                    pst != HM_ENGINE_E_HIP && pst != HM_ENGINE_E_RDMA)
                    local_st = merge_purge_status(local_st, HM_ENGINE_E_PROTOCOL);
                else
                    local_st = merge_purge_status(local_st, pst);
            }
        };
        hm_rdma_inline_exchange_t ex1{};
        ex1.length = kRevokeAckBytes;
        std::memcpy(ex1.local, &scope, sizeof(scope));
        ex1.local[8] = uint8_t(local_st == HM_ENGINE_OK);
        ex1.local[9] = uint8_t(kRevokeVersion);
        ex1.local[10] = uint8_t(local_st);
        ex1.local[11] = 1u;
        auto st1 = exchange_scrub_vote(e, ex1);
        if (st1 == HM_ENGINE_OK) merge_vote(ex1);
        explicit_bzero(&ex1, sizeof(ex1));
        if (st1 != HM_ENGINE_OK) {
            e.fabric_fatal = true;
            return st1;
        }
        if (transport_begun) {
            const hm_transport_status_t fst = hm_rdma_engine_scrub_finish(e.fabric.rdma);
            if (fst != HM_TRANSPORT_OK)
                local_st = merge_purge_status(local_st, map_tr_err(fst));
            else if (hm_rdma_engine_health(e.fabric.rdma) != HM_TRANSPORT_OK)
                local_st = merge_purge_status(local_st, HM_ENGINE_E_RDMA);
        }
        hm_rdma_inline_exchange_t ex2{};
        ex2.length = kRevokeAckBytes;
        std::memcpy(ex2.local, &scope, sizeof(scope));
        ex2.local[8] = uint8_t(local_st == HM_ENGINE_OK);
        ex2.local[9] = uint8_t(kRevokeVersion);
        ex2.local[10] = uint8_t(local_st);
        ex2.local[11] = 2u;
        auto st2 = exchange_scrub_vote(e, ex2);
        if (st2 == HM_ENGINE_OK) merge_vote(ex2);
        explicit_bzero(&ex2, sizeof(ex2));
        if (st2 != HM_ENGINE_OK) {
            e.fabric_fatal = true;
            return st2;
        }
    }
    if (e.fabric.rdma && hm_rdma_engine_health(e.fabric.rdma) != HM_TRANSPORT_OK)
        local_st = merge_purge_status(local_st, HM_ENGINE_E_RDMA);
    if (e.fabric_fatal || !e.fabric.connected || !e.fabric_ready) {
        e.fabric_fatal = true;
        return HM_ENGINE_E_RDMA;
    }
    if (local_st == HM_ENGINE_OK) return HM_ENGINE_OK;
    e.fabric_fatal = true;
    return local_st;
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
        if (cmd == kCmdPurge || cmd == kCmdRevoke) {
            if (cmd == kCmdPurge) next_layer = 0;
            uint64_t scope = word_count | (uint64_t(step_lo)<<32);
            if (!scope) return HM_ENGINE_E_PROTOCOL;
            st = purge_rank(e, scope, cmd == kCmdRevoke ? ScopeOp::Revoke : ScopeOp::Purge);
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
        if (st == HM_ENGINE_OK) st = snapshot_publish(e);
        step_profile::finish_publication(step_prof(e), st == HM_ENGINE_OK);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr,
                         "halomesh_runtime: worker forward_execute failed: %d step=%llu hip_last=%d\n",
                         int(st), static_cast<unsigned long long>(plan.step_id),
                         int(hipPeekAtLastError()));
            e.fabric_fatal.store(true, std::memory_order_release);
            return st;
        }
        e.last_step_id = plan.step_id;
        ++e.step_counter;
        maybe_emit_step_profile(e);
        if (e.decode_telemetry && (e.step_counter % 256u) == 0u) emit_mr_ffn_telemetry(e);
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
        if (!engine_release_fabric(static_cast<Engine &>(*eng))) return;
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
        if (eng) eng->fabric_fatal.store(true, std::memory_order_release);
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
        eng->pending_prefix.emplace(seq_id, PrefixRequest{scope_hash,prefix_target(token_count),id,cuts});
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

static hm_engine_status_t dispatch_scope_op(hm_engine_t *eng, uint64_t scope, ScopeOp op) {
    if (!eng || eng->cfg.rank || !scope) return HM_ENGINE_E_INVALID;
    const bool strict = op == ScopeOp::Revoke;
    try {
        std::lock_guard step(eng->step_mu);
        std::lock_guard fabric(eng->fabric_mu);
        const bool need_fabric = strict || eng->cfg.world_size > 1;
        if (need_fabric && (!eng->fabric.connected || !eng->fabric_ready)) {
            eng->fabric_fatal = true;
            (void)purge_rank(*eng, scope, op);
            return HM_ENGINE_E_RDMA;
        }
        hm_engine_status_t cmd_st = HM_ENGINE_OK;
        if (eng->fabric.connected && !eng->fabric_fatal) {
            const uint32_t cmd = strict ? kCmdRevoke : kCmdPurge;
            cmd_st = exchange_cmd(*eng, cmd, uint32_t(scope), uint32_t(scope >> 32),
                                  nullptr, nullptr, nullptr);
            if (cmd_st != HM_ENGINE_OK) eng->fabric_fatal = true;
        }
        auto st = purge_rank(*eng, scope, op);
        if (cmd_st != HM_ENGINE_OK) return cmd_st;
        if ((eng->fabric.connected || need_fabric) && st != HM_ENGINE_OK) eng->fabric_fatal = true;
        return st;
    } catch (...) {
        if (eng->fabric.connected || strict || eng->cfg.world_size > 1) eng->fabric_fatal = true;
        return HM_ENGINE_E_PROTOCOL;
    }
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_purge_scope(hm_engine_t *eng, uint64_t scope) {
    return dispatch_scope_op(eng, scope, ScopeOp::Purge);
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_revoke_scope(hm_engine_t *eng, uint64_t scope) {
    return dispatch_scope_op(eng, scope, ScopeOp::Revoke);
}

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_images_scoped(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash,
    const hm_runtime_image_t *images, uint32_t n_images) {
    try {
        if (validate_engine(eng) != HM_ENGINE_OK) return HM_ENGINE_E_INVALID;
        if (n_images && !images) return HM_ENGINE_E_INVALID;
        if (n_images > 32) return HM_ENGINE_E_CAPACITY;
        // Copy outside step_mu, but never install across a completed purge/revoke.
        uint64_t epoch, revoke_seq;
        {
            std::lock_guard lock(eng->step_mu);
            epoch = eng->vision_cache.epoch;
            revoke_seq = eng->vision_cache.revoke_seq;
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
        if (eng->vision_cache.epoch != epoch ||
            eng->vision_cache.revoked_since(revoke_seq, scope_hash) ||
            eng->pending_prefix.contains(seq_id) ||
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

extern "C" HM_RUNTIME_API hm_engine_status_t hm_engine_get_parked_state(
    hm_engine_t *eng, uint32_t seq_id, hm_runtime_parked_state_t *out_state,
    hm_runtime_parked_image_t *out_images, uint32_t image_cap) {
    if (!out_state) return HM_ENGINE_E_INVALID;
    *out_state = {};
    try {
        if (!eng || eng->cfg.rank) return HM_ENGINE_E_INVALID;
        std::lock_guard<std::mutex> lk(eng->step_mu);
        if (!eng->fabric_ready || eng->fabric_fatal.load(std::memory_order_acquire))
            return HM_ENGINE_E_RDMA;
        const SeqState *s = seq_lookup(*eng, seq_id, false);
        if (!s) return HM_ENGINE_E_INVALID;
        if (s->images.size() > 32u) return HM_ENGINE_E_PROTOCOL;
        const uint32_t image_count = uint32_t(s->images.size());
        uint64_t scope = s->prefix.scope;
        if (image_count) {
            scope = s->images[0].scope_hash;
            for (const auto &img : s->images) {
                if (!img.scope_hash || img.scope_hash != scope) {
                    scope = 0;
                    break;
                }
            }
        }
        uint32_t flags = 0;
        if (image_count) flags |= HM_PARKED_FLAG_HAS_IMAGES;
        if (s->prefix_end) flags |= HM_PARKED_FLAG_PREFIX_END;
        if (s->pruned_target) flags |= HM_PARKED_FLAG_PRUNED_TARGET;
        if (s->finished) flags |= HM_PARKED_FLAG_FINISHED;
        const uint32_t last_token =
            (s->history.end > s->history.begin &&
             ((s->history.end - 1u) % TokenHistory::capacity) < s->history.tokens.size())
                ? s->history.at(s->history.end - 1u)
                : 0u;
        out_state->scope_hash = scope;
        out_state->processed = s->processed;
        out_state->history_end = s->history.end;
        out_state->emitted = s->emitted;
        out_state->image_count = image_count;
        out_state->next_image = s->next_image;
        out_state->last_token_id = last_token;
        out_state->flags = flags;
        if (image_count > image_cap || (image_count && !out_images))
            return HM_ENGINE_E_CAPACITY;
        for (uint32_t i = 0; i < image_count; ++i) {
            const ImageStore &img = s->images[i];
            const bool dims_ok = img.n_llm_h > 0 && img.n_llm_w > 0 &&
                uint64_t(img.n_llm_h) * uint64_t(img.n_llm_w) + uint64_t(img.n_llm_h) + 2u <= 1024u &&
                img.n_llm == img.n_llm_h * img.n_llm_w;
            hm_runtime_parked_image_t &dst = out_images[i];
            dst = {};
            dst.scope_hash = img.scope_hash;
            dst.image_index = img.image_index;
            dst.n_llm_h = img.n_llm_h;
            dst.n_llm_w = img.n_llm_w;
            dst.policy = img.vision_policy;
            dst.encoded = (img.encoded && img.has_vision_key && dims_ok) ? 1u : 0u;
            std::memcpy(dst.vision_key, img.vision_key.data(), sizeof(dst.vision_key));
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
            if (auto sit = eng->seeds.find(seq_id); sit != eng->seeds.end()) {
                scrub_host_vec(sit->second.tokens, false);
                eng->seeds.erase(sit);
            }
            if (auto *s = seq_lookup(*eng,seq_id,false); s && s->external_source) {
                explicit_bzero(s->pending_drafts, sizeof(s->pending_drafts));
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
            for (auto &[id,s] : eng->seqs) scrub_host_string(s->pending_utf8);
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
