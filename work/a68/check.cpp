#include "step_profile.hpp"
#include <cassert>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>
using namespace hmrt;
using namespace step_profile;
enum hm_engine_status_t { HM_ENGINE_OK, HM_ENGINE_E_RDMA, HM_ENGINE_E_PROTOCOL, HM_ENGINE_E_HIP };
namespace previous {
#include "base.inc"
}
#include "graph.inc"

struct Clock {
    uint64_t time = 0, calls = 0, records = 0, syncs = 0, created = 0;
    bool sync_error = false, elapsed_error = false;
    uint64_t stamps[kMaxGpuEvents]{};
    static uint64_t now(void *ctx) noexcept {
        auto &c = *static_cast<Clock *>(ctx);
        ++c.calls;
        return c.time;
    }
    EventOps ops() {
        return {this,
            [](void *ctx, void **out) noexcept {
                auto &c = *static_cast<Clock *>(ctx);
                *out = &c.stamps[c.created++]; return true;
            },
            [](void *, void *) noexcept {},
            [](void *ctx, void *ev, void *) noexcept {
                auto &c = *static_cast<Clock *>(ctx);
                ++c.records; *static_cast<uint64_t *>(ev) = c.time; return true;
            },
            [](void *ctx, void *) noexcept {
                auto &c = *static_cast<Clock *>(ctx);
                ++c.syncs; return !c.sync_error;
            },
            [](void *ctx, void *a, void *b, float *ms) noexcept {
                *ms = float(*static_cast<uint64_t *>(b) - *static_cast<uint64_t *>(a)) / 1e6f;
                return !static_cast<Clock *>(ctx)->elapsed_error;
            }};
    }
};
constexpr uint64_t ms = 1000000;
struct Slot { unsigned kind; };
struct StepPlan { unsigned n_image_rows = 0, step_id = 1, rows = 1; std::vector<Slot> slots{{0}}; };
enum Failure { None, Cleanup, Snapshot, Draft, Callback, Device, Sync, Begin, Launch, Replay };
struct Engine {
    Engine *owner = nullptr;
    Clock clk;
    std::unique_ptr<StepProfiler> prof;
    StepPlan plan;
    void *stream = this;
    int gather_buf = 0, img_embed = 1;
    struct { unsigned rank = 0; } cfg;
    bool fabric_ready = true, fabric_fatal = false, decode_telemetry = false;
    unsigned last_step_id = 0, step_counter = 0, snapshots = 0;
    std::mutex step_mu, fabric_mu;
    Failure fail = None;
    void enable() {
        prof = std::make_unique<StepProfiler>();
        assert(prof->init(clk.ops(), Clock::now, &clk));
    }
};
#include "access.inc"
using hm_token_cb_t = void *;
using hipStream_t = void *;
struct hm_step_batch_t { unsigned step_id = 1; };
constexpr unsigned kSpecSlots = 8, kHidden = 1, kGatherBytes = 1, hipSuccess = 0;
int hipMemsetAsync(int end, int, size_t, hipStream_t stream) {
    auto &e = *static_cast<Engine *>(stream);
    e.clk.time += end ? 7 * ms : 5 * ms;
    return end && e.fail == Cleanup;
}
int hipPeekAtLastError() { return 0; }
void maybe_emit_step_profile(Engine &) {}
void emit_mr_ffn_telemetry(Engine &) {}
hm_engine_status_t step_plan_build(Engine &e, const hm_step_batch_t &, StepPlan &) {
    e.clk.time += 2 * ms; return HM_ENGINE_OK;
}
hm_engine_status_t step_plan_broadcast(Engine &e, StepPlan &, bool) {
    e.clk.time += 3 * ms; return HM_ENGINE_OK;
}
hm_engine_status_t snapshot_publish(Engine &e) {
    ++e.snapshots; e.clk.time += 11 * ms;
    return e.fail == Snapshot ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
hm_engine_status_t propose_batch(Engine &e, std::span<int>, unsigned, unsigned) {
    e.clk.time += 13 * ms; return e.fail == Draft ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
hm_engine_status_t check_device_error(Engine &e) {
    e.clk.time += 17 * ms; return e.fail == Device ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
hm_engine_status_t forward_execute(Engine &e, const StepPlan &plan, hm_token_cb_t, void *) {
    unsigned rows = plan.rows, decodes = 1, prefill_ready = 0, pending = 0;
    int requests[1]{};
    struct { hm_engine_status_t status; } sink{e.fail == Callback ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK};
#include "forward.inc"
    return finish();
}
#include "wrapper.inc"
hm_engine_status_t worker(Engine &e) {
    auto &plan = e.plan;
    hm_engine_status_t st;
#include "worker.inc"
    return st;
}

unsigned failures = 0;
void expect(bool ok, const char *name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failures += !ok;
}
void boundaries() {
    for (bool is_worker : {false, true}) {
        for (auto f : {None, Cleanup, Snapshot, Draft, Callback, Device, Sync}) {
            Engine e;
            e.enable();
            e.clk.sync_error = f == Sync;
            e.fail = f;
            e.plan.slots = {{1}};
            e.plan.n_image_rows = 1;
            auto st = is_worker ? worker(e) : run_step(e, {}, nullptr, nullptr);
            const auto &b = e.prof->bucket(Phase::Prefill, 1);
            assert(st == (f == None ? HM_ENGINE_OK : f == Callback ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_E_HIP));
            assert(e.snapshots == (f == None || f == Snapshot));
            assert(!e.prof->has_pending_publication());
            assert(b.host_steps == (f == None) && b.gpu_steps == (f == None));
            if (f == None) {
                std::printf("%s simulated wall=%lu ms published=%lu ms\n",
                    is_worker ? "worker" : "rank0", e.clk.time/ms, b.host_wall_ns/ms);
                expect(b.host_wall_ns == e.clk.time, "wall includes wrapper operations");
            }
        }
    }
    for (bool cancel : {false, true}) {
        Engine e;
        e.enable();
        e.plan.rows = 0;
        e.plan.slots.clear();
        if (cancel) e.plan.slots.push_back({3});
        assert(run_step(e, {}, nullptr, nullptr) == HM_ENGINE_OK);
        assert(e.step_counter == 1 && e.snapshots == 1);
        const auto &b = e.prof->bucket(Phase::Decode, 0, cancel);
        std::printf("zero rows slots=%d records=%lu syncs=%lu samples=%lu incomplete=%lu\n",
                    cancel, e.clk.records, e.clk.syncs, b.host_steps, b.incomplete_steps);
        expect(b.host_steps == 1, "successful zero-row step counted");
    }
    Engine off;
    assert(run_step(off, {}, nullptr, nullptr) == HM_ENGINE_OK);
    assert(!off.clk.calls && !off.clk.records && !off.clk.syncs && !off.prof);
    std::printf("PASS error propagation, discard and disabled fake callbacks. Graph bytes %zu -> %zu\n",
                sizeof(previous::DecodeGraph), sizeof(DecodeGraph));
}

#include "replay.inc"
hm_engine_status_t DecodeGraph::begin(void *stream) {
    profile = {};
    return static_cast<Engine *>(stream)->fail == Begin ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
hm_engine_status_t DecodeGraph::end(void *, hm_engine_status_t st) {
    if (st == HM_ENGINE_OK) exec = this;
    return st;
}
hm_engine_status_t DecodeGraph::replay(void *stream) {
    auto &e = *static_cast<Engine *>(stream);
    e.clk.time += 3*ms;
    return e.fail == Replay ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
hm_engine_status_t embed_rows(Engine &, unsigned) { return HM_ENGINE_OK; }
struct Program {
    unsigned rows = 0, cursor = 0;
    bool capturing = false;
    DecodeGraph graph;
    hm_engine_status_t replay(Engine &e, int, int) { return graph.replay(e.stream); }
};
hm_engine_status_t graph_step(Engine &e, Program &cp, bool whole, bool is_warm) {
    auto &graph = cp.graph;
    constexpr unsigned rows = 4, kCpOps = 1;
    int shape = 0, prefetch = 0, reduction = 0;
    struct { void *tx; } slot{&e};
    auto execute = [&] {
        auto *p = step_prof(e);
        const auto before = e.clk.records;
        { StageScope a(p, Stage::MoeRouted, e.stream);
          if (p) {
              p->note_moe_shared_api_dispatch();
              p->note_moe_route_api_dispatch();
          }
          e.clk.time += ms;
        }
        ++cp.cursor;
        if (whole || is_warm) assert(before == e.clk.records);
        return e.fail == Launch ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
    };
    if (whole) {
#include "cp.inc"
    }
    StageScope outer(step_prof(e), Stage::MoeRouted, e.stream);
    auto launch = [&](int *) { return execute(); };
    hm_engine_status_t st;
#include "warm.inc"
    return st;
}
void graphs() {
    for (bool whole : {false, true}) {
        for (auto f : {None, Begin, Launch, Replay}) {
            Engine e;
            e.enable();
            e.fail = f;
            Program cp;
            auto *p = step_prof(e);
            int runs = f == None ? 2 : 1;
            for (int i = 0; i < runs; ++i) {
                StepScope s(p, Phase::Decode, 4, e.stream);
                auto status = graph_step(e, cp, whole, true);
                assert(!cp.capturing);
                if (f == None) {
                    assert(status == HM_ENGINE_OK && s.finish());
                } else assert(status == HM_ENGINE_E_HIP);
            }
            auto &b = p->bucket(Phase::Decode, 4);
            if (f != None) {
                assert(!b.host_steps && !b.gpu_steps && !b.graph_captures && !b.graph_replays);
                continue;
            }
            assert(b.graph_replays == 2 && b.graph_captures == 1 && b.moe_shared_api_dispatch == 2);
            assert(b.gpu_moe_route_api_dispatch == 2 && b.gpu_suppressed_frames == 1);
            auto gpu = b.gpu_stage_ms;
            if (whole) {
                std::string line;
                p->emit_summary_to([&](const char *v) {
                    if (std::strstr(v, "clock=gpu")) line = v;
                }, 128, false);
                assert(!line.empty());
                expect(line.find("shared_ms_in_moe_routed=1") == std::string::npos,
                       "whole-graph shared work does not claim routed-stage timing");
            }

            assert(gpu[size_t(whole ? Stage::TargetGraph : Stage::MoeRouted)] == 7);
            std::printf("PASS graph capture + hit totals: simulated target_graph=%.0f routed=%.0f shared_dispatch=%lu\n",
                gpu[size_t(Stage::TargetGraph)], gpu[size_t(Stage::MoeRouted)], b.moe_shared_api_dispatch);
        }
        Engine off;
        Program cp;
        assert(graph_step(off, cp, whole, true) == HM_ENGINE_OK);
        assert(graph_step(off, cp, whole, true) == HM_ENGINE_OK);
        assert(!off.clk.calls && !off.clk.records && !off.clk.syncs && !cp.graph.profile.observable);
    }
    Engine e;
    e.enable();
    auto *p = step_prof(e);
    Program cold;
    StepScope eager(p, Phase::Decode, 4, e.stream);
    assert(graph_step(e, cold, false, false) == HM_ENGINE_OK && eager.finish());
    const auto &b = p->bucket(Phase::Decode, 4);
    assert(!b.graph_replays && !b.graph_captures && b.moe_shared_api_dispatch == 1);
    e.clk.elapsed_error = true;
    StepScope unavailable(p, Phase::Decode, 8, e.stream);
    p->note_graph_replay(GraphProperties{});
    assert(unavailable.finish());
    auto &u = p->bucket(Phase::Decode, 8);
    assert(u.host_steps == 1 && !u.gpu_steps && u.gpu_unavailable == 1);
    assert(u.fusion_unobservable == 1 && !u.gpu_fusion_unobservable);
    std::string line;
    p->emit_summary_to([&](const char *v) {
        if (std::strstr(v, "clock=gpu unavailable=1")) line = v;
    }, 128, true);
    std::printf("%s", line.c_str());
    expect(line.find("n=0 clock=gpu") != std::string::npos &&
           line.find("fusion_unobservable=1") == std::string::npos,
           "unavailable GPU summary uses GPU denominator and counters");
}

void lanes() {
    Engine a, b;
    a.enable(); b.owner = &a;
    auto *p = step_prof(a);
    StepScope s(p, Phase::Prefill, 8192, a.stream);
    a.clk.time = ms;
    std::optional<StageScope> attn;
    attn.emplace(p, Stage::AttnMla, a.stream);
    a.clk.time = 2*ms;
    std::atomic<bool> ready = false, resume = false;
    std::thread lane([&] {
        LaneScope l(step_prof(b));
        StageScope other(step_prof(b), Stage::MoeRouted, b.stream);
        { StageScope child(step_prof(b), Stage::Collectives, b.stream);
          a.clk.time = 4*ms; }
        ready.store(true); ready.notify_one();
        resume.wait(false);
        a.clk.time = 8*ms;
    });
    ready.wait(false);
    a.clk.time = 6*ms;
    attn.reset();
    resume.store(true); resume.notify_one();
    lane.join();
    a.clk.time = 10*ms;
    assert(s.finish());
    auto &r = p->bucket(Phase::Prefill, 8192);
    auto total = [](auto &v) { return std::accumulate(v.begin(), v.end(), 0.0); };
    assert(r.host_wall_ns == 10*ms && r.host_gap_ns == 3*ms && r.host_overlap_ns == 4*ms);
    assert(total(r.host_stage_ns) == 11*ms && r.host_stage_ns[size_t(Stage::Collectives)] == 2*ms);
    assert(r.gpu_wall_ms == 10 && r.gpu_gap_ms == 3 && r.gpu_overlap_ms == 4);
    assert(total(r.gpu_stage_ms) == 11 && r.gpu_stage_ms[size_t(Stage::Collectives)] == 2);
    std::puts("PASS two lanes on both clocks. Simulated stage sum 11 + gap 3 - overlap 4 = wall 10 ms");
}

void stale() {
    Engine e;
    e.enable();
    auto *p = step_prof(e);
    StepScope old(p, Phase::Prefill, 32, e.stream);
    std::optional<CaptureSuppressGuard> guard;
    guard.emplace(p);
    p->shutdown();
    e.clk.created = 0;
    assert(p->init(e.clk.ops(), Clock::now, &e.clk));
    StepScope next(p, Phase::Decode, 1, e.stream);
    {
        CaptureSuppressGuard fresh(p);
        assert(!old.finish() && !guard->observable());
        guard.reset();
        p->note_moe_shared_api_dispatch();
        assert(fresh.shared_api_dispatch() == 1);
    }
    assert(next.finish() && p->stale_scopes() == 2 && !p->is_active_on_this_thread());
    const bool accessible = p->accessible_on_thread();
    const bool started = p->begin_on_thread(e.stream);
    std::printf("stale predecessor after shutdown+init, fresh scope finished: access=%d unowned_begin=%d\n",
                accessible, started);
    expect(!accessible && !started, "no restored stale thread permission");
}

int main() {
    boundaries();
    graphs();
    lanes();
    stale();
    std::printf("Independent expectations failed: %u\n", failures);
    return failures != 0;
}
