// GENERATED from src/mf8tree
// ---- emit ----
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
    try {
        s.history.append(token, engine.suffix_limit != 0);
    } catch (...) {
        // The callback already accepted this token and the append then failed:
        // the delivery happened and the commit did not. Both facts are kept, so
        // the census never claims a commit that never happened and never erases
        // a delivery that did. The failure still propagates unchanged.
        if (timed && stream) ++stream->accepted_uncommitted;
        throw;
    }
    // Counted after the append: a token whose callback threw never got here.
    if (timed && stream) ++stream->committed;
    if (eos) s.finished = true;
}
// ---- run_step ----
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
// ---- abi ----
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
