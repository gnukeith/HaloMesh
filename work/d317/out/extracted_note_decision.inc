    auto note_decision = [&](SeqState &s, unsigned slot_i, uint32_t row, uint32_t tok,
                             uint8_t in_run, const dec_cap::SampleTrace *smp = nullptr) {
        if (!dec_capture_on || row >= plan.rows.size() || slot_i >= plan.slots.size()) return;
        e.spec_telemetry.note_decision(
            build_decision(e, s, plan, plan.slots[slot_i], slot_i, row, tok, in_run, smp));
    };
