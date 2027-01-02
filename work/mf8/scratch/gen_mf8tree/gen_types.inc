// GENERATED from src/mf8tree
// ---- token_sink ----
struct TokenSink {
    Engine &engine;
    hm_token_cb_t callback;
    void *context;
    hm_engine_status_t status = HM_ENGINE_OK;
    // F12 delivery census. The caller counts model commits; these count what the
    // client callback did with them. A non-zero callback return latches
    // `status`, so later commits are still committed but their callbacks are
    // suppressed. No allocation, no logging, no reordering.
    uint32_t delivered_accepted = 0;
    uint32_t delivered_refused = 0;
    uint32_t delivered_suppressed = 0;
    uint32_t delivered_unattempted = 0;
    uint64_t callback_ns = 0; // wall time inside client callbacks only
    // Census of the stream being emitted, counted at the moment each event
    // happens so no later failure can erase it. Null unless the call site armed
    // it, and only armed while telemetry is enabled.
    spec_telem::StreamCensus *stream = nullptr;
    void emit(SeqState &s, unsigned slot, uint32_t token);
};
// ---- cb_scope ----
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
    };
// ---- step_state ----
struct StepTelemetryState {
    bool on = false;
    bool begun = false;
    bool finalized = false;
    bool profile_closed = false;
    uint64_t end_ns = 0;
    int status = -1;
};
// ---- step_lock ----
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
