// CPU-only finite-state review for the d100 telemetry-lifetime question.
//
// Models:
//   A. Concrete Rust FfiBackend / LiveRuntimeBackend lifetime:
//      one engine worker thread, Arc ownership, queue shutdown, join-before-destroy,
//      open-failure destroys, worker panic/fatal paths, worker-thread self-drop.
//   B. Counterfactual direct-C-API destroy/run_step overlap under the existing
//      engine mutexes (fabric_mu only covers the step's middle, not its telemetry tail).
//   C. Engine lock-order graph and pairwise deadlock reachability.
//
// The base models must have no reachable hazard. Each negative-control mutant must
// produce a concrete hazard trace; a model that cannot fail is not evidence.
#include <array>
#include <iostream>
#include <map>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Trace {
    bool hazard = false;
    std::string reason;
    std::vector<std::string> actions;
    size_t visited = 0;
};

// ---------------------------------------------------------------------------
// A. Rust FfiBackend lifecycle model
// ---------------------------------------------------------------------------
enum class Rw { None, Idle, InStep, Finalizing, Broken, Exited };
enum class Rd { None, Entered, QueueClosed, Joining, ReadyDestroy, Destroying, Destroyed };
enum class Rt { Off, Configured, Active, Stopping, Stopped };

struct RState {
    int arcs = 2; // strong owners; a temporary API Arc is added while api==true
    Rw w = Rw::None;
    Rd d = Rd::None;
    Rt t = Rt::Configured;
    bool handle = false;       // worker: Mutex<Option<JoinHandle>> is Some
    bool qclosed = false;      // JobQueue::closed
    bool job = false;          // at least one queued/active job
    bool api = false;          // an Arc-holding API call is in flight
    bool retained = false;     // engine_release_fabric returned false (leaked alive)

    auto operator<=>(const RState&) const = default;
};

struct RModel {
    bool skip_join_mutant = false;
    bool stopped_initial = false;
};

bool step_active(Rw w) { return w == Rw::InStep || w == Rw::Finalizing; }

// Return a hazard only when the state represents a real inadmissible overlap.
std::optional<std::string> rust_state_hazard(const RState& s) {
    if (s.d == Rd::Destroying && step_active(s.w))
        return "engine_release_fabric active while run_step is active";
    if ((s.t == Rt::Stopping || s.t == Rt::Stopped) && step_active(s.w))
        return "telemetry stopped/stopping while run_step is active";
    if (s.d == Rd::Destroyed && step_active(s.w))
        return "hm_engine_destroy completed while run_step is active";
    return std::nullopt;
}

std::optional<std::string> rust_transition_hazard(const RState& from, const RState&,
                                                  const std::string& act) {
    const bool telem_call = act == "worker_begin_step" || act == "worker_enter_finalize" ||
                            act == "worker_finalize" || act == "worker_step_error";
    if (telem_call && (from.t == Rt::Stopping || from.t == Rt::Stopped))
        return "run_step telemetry call after stop_output";
    if (telem_call && (from.d == Rd::Destroying || from.d == Rd::Destroyed))
        return "run_step telemetry call during/after engine destruction";
    if ((act == "drop_destroy_start" || act == "drop_destroy_finish" ||
         act == "drop_destroy_fail") && step_active(from.w))
        return "teardown enters engine_release_fabric while run_step is active";
    return std::nullopt;
}

struct RNode {
    RState s;
    std::vector<std::string> path;
};

Trace explore_rust(const RModel& model) {
    Trace out;
    std::map<RState, bool> seen;
    std::queue<RNode> q;
    RState init;
    init.t = model.stopped_initial ? Rt::Off : Rt::Configured;
    seen[init] = true;
    q.push({init, {"init(open_ok, arcs=2, telemetry=" +
                       std::string(init.t == Rt::Off ? "off" : "on") + ")"}});

    auto push = [&](const RState& from, const RState& to, const std::string& act,
                    const std::vector<std::string>& path) {
        auto th = rust_transition_hazard(from, to, act);
        auto sh = rust_state_hazard(to);
        if (th || sh) {
            if (!out.hazard) {
                out.hazard = true;
                out.reason = th ? *th : *sh;
                out.actions = path;
                out.actions.push_back(act);
            }
            return;
        }
        if (seen.emplace(to, true).second)
            q.push({to, [&] {
                auto p = path;
                p.push_back(act);
                return p;
            }()});
    };

    while (!q.empty() && !out.hazard) {
        RNode cur = std::move(q.front());
        q.pop();
        ++out.visited;
        const RState& s = cur.s;

        // Arc-holding API call: models FfiBackend::submit_async's temporary
        // Arc clone (and other &self calls that hold an owner while running).
        if (s.d == Rd::None && !s.api && s.arcs > 0) {
            RState n = s;
            n.api = true;
            n.arcs++;
            push(s, n, "api_start(hold Arc)", cur.path);
        }
        if (s.api && s.d == Rd::None) {
            if (!s.qclosed) {
                RState n = s;
                if (n.w == Rw::None) {
                    n.handle = true;
                    n.w = Rw::Idle;
                    n.job = true;
                } else if (n.w == Rw::Idle) {
                    n.job = true;
                } else if (n.w == Rw::InStep || n.w == Rw::Finalizing) {
                    n.job = true; // queued behind the active step
                }
                push(s, n, "api_submit(start_worker/queue.push)", cur.path);
            } else {
                RState n = s;
                if (n.w == Rw::None) {
                    n.handle = true;
                    n.w = Rw::Idle; // start_worker runs before queue.push fails
                }
                push(s, n, "api_submit(queue closed: spawn then reject)", cur.path);
            }
        }
        if (s.api) {
            RState n = s;
            n.arcs--;
            n.api = false;
            if (n.arcs == 0) n.d = Rd::Entered; // last Arc released -> Drop::drop
            push(s, n, "api_end(release temporary Arc)", cur.path);
        }
        if (s.d == Rd::None) {
            // begin_shutdown() only closes the JobQueue; it does not touch ctx.
            if (!s.qclosed && s.arcs > 0) {
                RState n = s;
                n.qclosed = true;
                push(s, n, "begin_shutdown(queue.close)", cur.path);
            }
            // Drop an owner/scheduler Arc. With api==true, arcs==1 is the
            // temporary API Arc, so no non-API owner exists to drop there.
            const int floor = s.api ? 1 : 0;
            if (s.arcs > floor) {
                RState n = s;
                n.arcs--;
                if (n.arcs == 0) n.d = Rd::Entered;
                push(s, n, "drop_arc(owner)", cur.path);
            }
        }

        // Engine worker thread.
        if (s.w == Rw::Idle && s.job && !s.qclosed) {
            RState n = s;
            n.w = Rw::InStep;
            if (n.t == Rt::Configured) n.t = Rt::Active;
            push(s, n, "worker_begin_step(begin_step)", cur.path);
        }
        if (s.w == Rw::InStep) {
            RState n = s;
            n.w = Rw::Finalizing;
            push(s, n, "worker_enter_finalize", cur.path);
        }
        if (s.w == Rw::Finalizing) {
            RState n = s;
            n.w = Rw::Idle;
            n.job = false;
            if (n.t == Rt::Active) n.t = Rt::Configured;
            push(s, n, "worker_finalize(finalize_step/maybe_emit)", cur.path);
        }
        if (s.w == Rw::InStep || s.w == Rw::Finalizing) {
            RState n = s;
            n.w = Rw::Broken;
            n.job = false;
            if (n.t == Rt::Active) n.t = Rt::Configured;
            push(s, n, "worker_step_error(fatal status)", cur.path);
        }
        if (s.w == Rw::Idle) {
            RState n = s;
            n.w = Rw::Broken;
            n.qclosed = true; // WorkerPanicGuard closes the queue
            n.job = false;
            push(s, n, "worker_panic(WorkerPanicGuard)", cur.path);
        }
        if ((s.w == Rw::Idle || s.w == Rw::Broken) && s.qclosed && !s.job) {
            RState n = s;
            n.w = Rw::Exited;
            push(s, n, "worker_exit(loop sees closed)", cur.path);
        }

        // FfiBackend::drop, driven by the thread that released the last Arc.
        if (s.d == Rd::Entered) {
            RState n = s;
            n.qclosed = true; // self.queue.shutdown()
            n.d = Rd::QueueClosed;
            push(s, n, "drop_queue_shutdown", cur.path);
        }
        if (s.d == Rd::QueueClosed) {
            RState n = s;
            n.d = s.handle ? Rd::Joining : Rd::ReadyDestroy;
            push(s, n, s.handle ? "drop_take_handle -> join" : "drop_no_worker -> destroy",
                 cur.path);
        }
        if (s.d == Rd::Joining && (s.w == Rw::Exited || model.skip_join_mutant)) {
            RState n = s;
            n.d = Rd::ReadyDestroy;
            push(s, n, model.skip_join_mutant && s.w != Rw::Exited
                            ? "MUTANT drop_join WITHOUT worker exit"
                            : "drop_join(worker exited)",
                 cur.path);
        }
        if (s.d == Rd::ReadyDestroy) {
            RState n = s;
            n.d = Rd::Destroying;
            if (n.t != Rt::Off) n.t = Rt::Stopping;
            push(s, n, "drop_destroy_start(engine_release_fabric)", cur.path);
        }
        if (s.d == Rd::Destroying) {
            {
                RState n = s;
                n.d = Rd::Destroyed;
                if (n.t != Rt::Off) n.t = Rt::Stopped;
                push(s, n, "drop_destroy_finish(drained=true)", cur.path);
            }
            {
                RState n = s;
                n.d = Rd::Destroyed;
                n.retained = true;
                if (n.t != Rt::Off) n.t = Rt::Stopped;
                push(s, n, "drop_destroy_finish(drained=false: engine retained)", cur.path);
            }
        }
    }
    return out;
}

// Worker-thread self-drop branch (FfiBackend::drop sees current_thread == worker).
struct SelfState {
    bool in_step = true;
    bool skipped = false;
    bool destroy_started = false;
    bool telemetry_stopped = false;
    auto operator<=>(const SelfState&) const = default;
};

Trace explore_self(bool mutant_self_calls_destroy) {
    Trace out;
    std::map<SelfState, bool> seen;
    std::queue<std::pair<SelfState, std::vector<std::string>>> q;
    SelfState init;
    q.push({init, {"init(worker holds last Arc while inside run_step)"}});
    while (!q.empty() && !out.hazard) {
        auto [s, path] = std::move(q.front());
        q.pop();
        if (!seen.emplace(s, true).second) continue;
        ++out.visited;
        if ((s.destroy_started || s.telemetry_stopped) && s.in_step) {
            out.hazard = true;
            out.reason = "self-drop entered destroy/stop while run_step is active";
            out.actions = path;
            break;
        }
        if (!s.skipped && s.in_step) {
            SelfState n = s;
            if (mutant_self_calls_destroy) {
                n.destroy_started = true;
                n.telemetry_stopped = true;
            } else {
                n.skipped = true; // returns before join/destroy
            }
            auto p = path;
            p.push_back(mutant_self_calls_destroy ? "MUTANT self_drop calls destroy"
                                                   : "self_drop skips join/destroy");
            q.push({n, std::move(p)});
        }
        if (s.skipped && s.in_step) {
            SelfState n = s;
            n.in_step = false;
            auto p = path;
            p.push_back("worker_finalize after self-drop returned");
            q.push({n, std::move(p)});
        }
    }
    return out;
}

// Open-failure paths: connect/load failure before the backend is returned to a caller.
enum class OStage { Start, Loaded, ConnectConfigured, PrefillStarted, Destroying, Destroyed };
struct OState {
    OStage stage = OStage::Start;
    bool step_started = false;
    bool telemetry_stopped = false;
    auto operator<=>(const OState&) const = default;
};

Trace explore_open(bool mutant_step_before_return) {
    Trace out;
    std::map<OState, bool> seen;
    std::queue<std::pair<OState, std::vector<std::string>>> q;
    q.push({OState{}, {"init(open not returned to any caller)"}});
    auto add = [&](const OState& from, const OState& to, const std::string& act,
                   const std::vector<std::string>& path) {
        (void)from;
        if ((to.stage == OStage::Destroying) && to.step_started) {
            out.hazard = true;
            out.reason = "open-failure destroy overlaps a step that should not exist";
            out.actions = path;
            out.actions.push_back(act);
            return;
        }
        if (to.telemetry_stopped && to.step_started) {
            out.hazard = true;
            out.reason = "open-failure telemetry stop with step active";
            out.actions = path;
            out.actions.push_back(act);
            return;
        }
        if (seen.emplace(to, true).second) {
            auto p = path;
            p.push_back(act);
            q.push({to, std::move(p)});
        }
    };
    while (!q.empty() && !out.hazard) {
        auto [s, path] = std::move(q.front());
        q.pop();
        ++out.visited;
        if (s.stage == OStage::Start) {
            {
                OState n;
                n.stage = OStage::Destroyed;
                n.telemetry_stopped = false;
                add(s, n, "create fails -> destroy (no worker/step)", path);
            }
            {
                OState n;
                n.stage = OStage::Loaded;
                add(s, n, "create ok -> load_shards", path);
            }
        }
        if (s.stage == OStage::Loaded) {
            {
                OState n;
                n.stage = OStage::Destroyed;
                add(s, n, "load_shards fails -> destroy (no worker/step)", path);
            }
            {
                OState n;
                n.stage = OStage::ConnectConfigured; // runtime_options starts telemetry
                add(s, n, "connect ok through runtime_options (telemetry configured)", path);
            }
        }
        if (s.stage == OStage::ConnectConfigured) {
            {
                OState n;
                n.stage = OStage::Destroyed;
                n.telemetry_stopped = true;
                add(s, n, "connect fails -> destroy (stops configured telemetry, no step)", path);
            }
            {
                OState n;
                n.stage = OStage::PrefillStarted; // C++ prefill worker only, not run_step
                add(s, n, "connect reaches start_prefill_worker (no step yet)", path);
            }
            if (mutant_step_before_return) {
                OState n = s;
                n.step_started = true;
                add(s, n, "MUTANT step before open returned", path);
            }
        }
        if (s.stage == OStage::PrefillStarted) {
            OState n;
            n.stage = OStage::Destroyed;
            n.telemetry_stopped = true;
            add(s, n, "connect thread-spawn failure -> destroy (stops prefill, no run_step)",
                path);
        }
        if (s.step_started && s.stage != OStage::Destroyed) {
            OState n = s;
            n.stage = OStage::Destroying;
            add(s, n, "destroy after mutant step", path);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// B. Counterfactual engine-lock model for direct C ABI concurrent destroy/step
// ---------------------------------------------------------------------------
enum class StepPhase {
    PreCheck,
    LockStep,
    BeginTelemetry,
    BuildPlan,
    LockFabric,
    ForwardTelemetry,
    UnlockFabric,
    FinalizeTelemetry,
    UnlockStep,
    Done
};
enum class RelPhase {
    Start,
    JoinHb,
    LockFabric,
    ShutdownCmd,
    UnlockFabric,
    WorkspaceFree,
    ReadyStop,
    Done
};

struct EngineLockState {
    StepPhase step = StepPhase::PreCheck;
    RelPhase rel = RelPhase::Start;
    int step_owner = -1;    // 0 = step thread, 1 = release thread
    int fabric_owner = -1;  // 0 = step thread, 1 = release thread, 2 = hb (try-lock)
    bool healthy_rank0 = true;
    bool telemetry_final = false;
    auto operator<=>(const EngineLockState&) const = default;
};

struct EngineLockTrace {
    bool hazard = false;
    bool deadlock = false;
    std::string reason;
    std::vector<std::string> actions;
    size_t visited = 0;
};

bool stop_done(const EngineLockState& s) {
    return s.telemetry_final || s.rel == RelPhase::Done;
}

std::optional<std::string> engine_lock_transition_hazard(
    const EngineLockState& from, const EngineLockState&, const std::string& act) {
    if (from.step == StepPhase::FinalizeTelemetry &&
        act == "release: emit_drain_queued + stop_output")
        return "post-fabric telemetry tail: stop_output overlaps pending finalize_step";
    if (act == "step: finalize/periodic telemetry tail (step_mu only)" && stop_done(from))
        return "post-fabric telemetry tail: finalize_step runs after stop_output";
    return std::nullopt;
}

EngineLockTrace explore_engine_locks() {
    EngineLockTrace out;
    std::map<EngineLockState, bool> seen;
    std::queue<std::pair<EngineLockState, std::vector<std::string>>> q;
    EngineLockState init;
    q.push({init, {"init(healthy rank0, existing locks, non-admissible concurrent destroy)"}});
    auto add = [&](const EngineLockState& from, EngineLockState to, const std::string& act,
                   const std::vector<std::string>& path) {
        auto h = engine_lock_transition_hazard(from, to, act);
        if (h) {
            if (!out.hazard) {
                out.hazard = true;
                out.reason = *h;
                out.actions = path;
                out.actions.push_back(act);
            }
            return;
        }
        if (seen.emplace(to, true).second) {
            auto p = path;
            p.push_back(act);
            q.push({std::move(to), std::move(p)});
        }
    };
    while (!q.empty() && !out.hazard) {
        auto [s, path] = std::move(q.front());
        q.pop();
        ++out.visited;

        // Step thread, following run_step at engine.cpp:2116-2187.
        switch (s.step) {
        case StepPhase::PreCheck: {
            EngineLockState n = s;
            n.step = StepPhase::LockStep;
            add(s, n, "step: precheck fabric_ready/fatal (no lock)", path);
            break;
        }
        case StepPhase::LockStep:
            if (s.step_owner == -1) {
                EngineLockState n = s;
                n.step = StepPhase::BeginTelemetry;
                n.step_owner = 0;
                add(s, n, "step: lock step_mu", path);
            }
            break;
        case StepPhase::BeginTelemetry:
            if (s.step_owner == 0) {
                // begin_step() executes under step_mu (engine.cpp:2123-2124).
                EngineLockState n = s;
                n.step = StepPhase::BuildPlan;
                add(s, n, "step: begin_step telemetry under step_mu", path);
            }
            break;
        case StepPhase::BuildPlan: {
            EngineLockState n = s;
            n.step = StepPhase::LockFabric;
            add(s, n, "step: step_plan_build (no fabric_mu)", path);
            break;
        }
        case StepPhase::LockFabric:
            if (s.fabric_owner == -1) {
                EngineLockState n = s;
                n.step = StepPhase::ForwardTelemetry;
                n.fabric_owner = 0;
                add(s, n, "step: lock fabric_mu", path);
            }
            break;
        case StepPhase::ForwardTelemetry:
            if (s.fabric_owner == 0 && s.step_owner == 0) {
                // forward_execute telemetry under step_mu AND fabric_mu.
                EngineLockState n = s;
                n.step = StepPhase::UnlockFabric;
                add(s, n, "step: forward_execute telemetry under both locks", path);
            }
            break;
        case StepPhase::UnlockFabric:
            if (s.fabric_owner == 0) {
                EngineLockState n = s;
                n.step = StepPhase::FinalizeTelemetry;
                n.fabric_owner = -1;
                add(s, n, "step: unlock fabric_mu (still holds step_mu)", path);
            }
            break;
        case StepPhase::FinalizeTelemetry:
            if (s.step_owner == 0) {
                // finalize/maybe_emit telemetry at engine.cpp:2181-2182: no fabric_mu.
                EngineLockState n = s;
                n.step = StepPhase::UnlockStep;
                add(s, n, "step: finalize/periodic telemetry tail (step_mu only)", path);
            }
            break;
        case StepPhase::UnlockStep:
            if (s.step_owner == 0) {
                EngineLockState n = s;
                n.step = StepPhase::Done;
                n.step_owner = -1;
                add(s, n, "step: unlock step_mu", path);
            }
            break;
        case StepPhase::Done:
            break;
        }

        // Release thread, following engine_release_fabric at engine.cpp:1561-1586.
        if (s.rel == RelPhase::Start) {
            EngineLockState n = s;
            n.rel = RelPhase::JoinHb;
            add(s, n, "release: hb_stop + join hb_thread", path);
        }
        if (s.rel == RelPhase::JoinHb) {
            EngineLockState n = s;
            n.rel = s.healthy_rank0 ? RelPhase::LockFabric : RelPhase::WorkspaceFree;
            add(s, n, s.healthy_rank0 ? "release: joined hb -> rank0 fabric_mu"
                                       : "release: fatal path skips fabric_mu",
                path);
        }
        if (s.rel == RelPhase::LockFabric && s.fabric_owner == -1) {
            EngineLockState n = s;
            n.rel = RelPhase::ShutdownCmd;
            n.fabric_owner = 1;
            add(s, n, "release: lock fabric_mu for kCmdShutdown", path);
        }
        if (s.rel == RelPhase::ShutdownCmd && s.fabric_owner == 1) {
            EngineLockState n = s;
            n.rel = RelPhase::UnlockFabric;
            add(s, n, "release: exchange kCmdShutdown", path);
        }
        if (s.rel == RelPhase::UnlockFabric && s.fabric_owner == 1) {
            EngineLockState n = s;
            n.rel = RelPhase::WorkspaceFree;
            n.fabric_owner = -1;
            add(s, n, "release: unlock fabric_mu", path);
        }
        if (s.rel == RelPhase::WorkspaceFree) {
            EngineLockState n = s;
            n.rel = RelPhase::ReadyStop;
            add(s, n, "release: workspace_free (no step_mu)", path);
        }
        if (s.rel == RelPhase::ReadyStop) {
            EngineLockState n = s;
            n.rel = RelPhase::Done;
            n.telemetry_final = true;
            add(s, n, "release: emit_drain_queued + stop_output", path);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// C. Lock-order graph and pairwise deadlock reachability
// ---------------------------------------------------------------------------
struct Op {
    std::string name;
    std::vector<int> order; // 0 = step_mu, 1 = fabric_mu
};

bool graph_has_cycle(const std::vector<Op>& ops) {
    const int n = 2;
    bool edge[n][n] = {};
    for (const auto& op : ops)
        for (size_t i = 0; i < op.order.size(); ++i)
            for (size_t j = i + 1; j < op.order.size(); ++j)
                edge[op.order[i]][op.order[j]] = true;
    // DFS with 3 colors.
    std::array<int, 2> color{0, 0};
    auto dfs = [&](auto&& self, int u) -> bool {
        color[u] = 1;
        for (int v = 0; v < n; ++v) {
            if (!edge[u][v]) continue;
            if (color[v] == 1) return true;
            if (color[v] == 0 && self(self, v)) return true;
        }
        color[u] = 2;
        return false;
    };
    for (int i = 0; i < n; ++i)
        if (color[i] == 0 && dfs(dfs, i)) return true;
    return false;
}

struct LockPairState {
    int stage[2] = {0, 0}; // 0..len = next acquisition; len+1 = done/released
    int owner[2] = {-1, -1};
    auto operator<=>(const LockPairState&) const = default;
};

bool pair_deadlock(const std::vector<int>& a, const std::vector<int>& b) {
    const std::array<std::vector<int>, 2> orders{a, b};
    std::map<LockPairState, bool> seen;
    std::queue<LockPairState> q;
    LockPairState init;
    seen[init] = true;
    q.push(init);
    while (!q.empty()) {
        LockPairState s = q.front();
        q.pop();
        bool moved = false;
        for (int t = 0; t < 2; ++t) {
            const auto& ord = orders[t];
            if (s.stage[t] < int(ord.size())) {
                int lock = ord[s.stage[t]];
                if (s.owner[lock] == -1 || s.owner[lock] == t) {
                    LockPairState n = s;
                    n.owner[lock] = t;
                    n.stage[t]++;
                    if (seen.emplace(n, true).second) q.push(n);
                    moved = true;
                }
            } else if (s.stage[t] == int(ord.size())) {
                LockPairState n = s;
                for (int lock : ord)
                    if (n.owner[lock] == t) n.owner[lock] = -1;
                n.stage[t]++;
                if (seen.emplace(n, true).second) q.push(n);
                moved = true;
            }
        }
        if (!moved) {
            // No thread can acquire or release; both must still be unfinished.
            if (s.stage[0] <= int(orders[0].size()) ||
                s.stage[1] <= int(orders[1].size()))
                return true;
        }
    }
    return false;
}

bool all_pairs_deadlock_free(const std::vector<Op>& ops, std::string* who = nullptr) {
    for (size_t i = 0; i < ops.size(); ++i) {
        for (size_t j = i; j < ops.size(); ++j) {
            if (pair_deadlock(ops[i].order, ops[j].order)) {
                if (who) *who = ops[i].name + " vs " + ops[j].name;
                return false;
            }
        }
    }
    return true;
}

int g_failures = 0;
void require(bool cond, const std::string& what) {
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

void print_trace(const std::string& label, const Trace& t) {
    std::cout << label << ": hazard=" << (t.hazard ? "yes" : "no")
              << " visited=" << t.visited << " reason=" << t.reason << "\n";
    if (t.hazard) {
        for (const auto& a : t.actions) std::cout << "  " << a << "\n";
    }
}

} // namespace

int main() {
    // A. Normal Rust FfiBackend lifecycle, telemetry enabled and disabled.
    for (bool off : {false, true}) {
        RModel m;
        m.stopped_initial = off;
        Trace base = explore_rust(m);
        require(!base.hazard, std::string("base Rust lifecycle must serialize: ") +
                                  (off ? "disabled" : "enabled") +
                                  " hazard=" + base.reason);
        require(base.visited > 50, "base model explored too few states");
        std::cout << "rust_lifecycle(" << (off ? "telemetry=off" : "telemetry=on")
                  << "): safe visited=" << base.visited << "\n";
    }

    // Negative control 1: drop no longer waits for the joined worker.
    {
        RModel m;
        m.skip_join_mutant = true;
        Trace mut = explore_rust(m);
        print_trace("rust_lifecycle(MUTANT skip join)", mut);
        require(mut.hazard, "skip-join mutant must expose release/step overlap");
    }

    // Worker-thread self-drop branch: base skips destroy; mutant that destroys must fail.
    {
        Trace base = explore_self(false);
        require(!base.hazard && base.visited > 0, "self-drop skip branch must be safe");
        std::cout << "self_drop_skip: safe visited=" << base.visited << "\n";
        Trace mut = explore_self(true);
        print_trace("self_drop(MUTANT destroy)", mut);
        require(mut.hazard, "self-drop destroy mutant must expose overlap");
    }

    // Open-failure paths: no step exists before the backend is handed to a caller.
    {
        Trace base = explore_open(false);
        require(!base.hazard && base.visited > 0, "open-failure paths must be safe");
        std::cout << "open_failure_paths: safe visited=" << base.visited << "\n";
        Trace mut = explore_open(true);
        print_trace("open_failure(MUTANT step before return)", mut);
        require(mut.hazard, "open-return mutant must expose destroy/step overlap");
    }

    // B. If concurrent destroy were allowed, existing fabric_mu does not cover the tail.
    {
        EngineLockTrace t = explore_engine_locks();
        print_trace("engine_locks(existing, non-admissible concurrent destroy)", Trace{
            t.hazard, t.reason, t.actions, t.visited});
        require(t.hazard, "counterfactual concurrent destroy/step must expose telemetry hazard");
        require(t.reason.find("tail") != std::string::npos ||
                    t.reason.find("stop_output") != std::string::npos,
                "engine-lock counterexample must be the post-fabric telemetry tail");
    }

    // C. Lock order graph and pairwise deadlock reachability.
    const std::vector<Op> current = {
        {"run_step", {0, 1}},
        {"dispatch_scope_op", {0, 1}},
        {"vision_slice/vision_command", {0, 1}},
        {"hb_thread(try_lock)", {1}},
        {"engine_release_fabric", {1}},
        {"single_step_api", {0}},
    };
    require(!graph_has_cycle(current), "current lock graph must be acyclic");
    std::string pair;
    require(all_pairs_deadlock_free(current, &pair),
            "current lock pairs must be deadlock-free: " + pair);
    std::cout << "lock_order(current): acyclic, pairwise-deadlock-free\n";

    std::vector<Op> mutant = current;
    mutant.push_back({"MUTANT_reverse_fabric_to_step", {1, 0}});
    require(graph_has_cycle(mutant), "reverse-edge mutant must expose a lock cycle");
    require(!all_pairs_deadlock_free(mutant, &pair),
            "reverse-edge mutant must expose a deadlock pair");
    std::cout << "lock_order(MUTANT reverse edge): cycle/pair-deadlock detected ("
              << pair << ")\n";

    // Conditional engine.cpp lock candidate if concurrent destroy were supported:
    // step_mu before fabric_mu adds no edge beyond existing step->fabric.
    std::vector<Op> candidate = current;
    candidate.push_back({"engine_release_fabric_if_step_mu", {0, 1}});
    require(!graph_has_cycle(candidate), "step_mu->fabric_mu candidate must remain acyclic");
    require(all_pairs_deadlock_free(candidate, &pair),
            "step_mu->fabric_mu candidate must remain deadlock-free: " + pair);
    std::cout << "lock_order(candidate step_mu->fabric_mu): acyclic, pairwise-deadlock-free\n";

    if (g_failures) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all lifecycle_fsm checks passed\n";
    return 0;
}
