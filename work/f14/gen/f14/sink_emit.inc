void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token) {
    const bool eos = s.sp.eos_token_id && token == s.sp.eos_token_id;
    const bool rank0 = !engine.cfg.rank;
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
            const bool timed = engine.spec_telemetry.enabled();
            const uint64_t t0 = timed ? engine.spec_telemetry.now_ns() : 0u;
            const bool refused = callback(context,&event) != 0;
            if (timed)
                callback_ns += spec_telem::delta_ns(t0, engine.spec_telemetry.now_ns());
            if (refused) {
                status = HM_ENGINE_E_PROTOCOL;
                ++delivered_refused;
            } else {
                ++delivered_accepted;
            }
        } else {
            // A latched refusal suppresses this callback. The token is still
            // committed by the model and the engine status is unchanged.
            ++delivered_suppressed;
        }
    } else {
        ++delivered_unattempted;
    }
    ++s.emitted;
    s.history.append(token, engine.suffix_limit != 0);
    if (eos) s.finished = true;
}
