void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token) {
    const bool eos = s.sp.eos_token_id && token == s.sp.eos_token_id;
    if (!engine.cfg.rank && callback && status == HM_ENGINE_OK) {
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
        if (callback(context,&event)) status = HM_ENGINE_E_PROTOCOL;
    }
    ++s.emitted;
    s.history.append(token, engine.suffix_limit != 0);
    if (eos) s.finished = true;
}
