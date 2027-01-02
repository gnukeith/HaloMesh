                if (!prefill && spec_telem_on) {
                    const uint32_t acc0 = sink.delivered_accepted;
                    const uint32_t ref0 = sink.delivered_refused;
                    const uint32_t sup0 = sink.delivered_suppressed;
                    const uint32_t una0 = sink.delivered_unattempted;
                    uint32_t committed = 0;
                    for (uint32_t tok_id : emitted_tokens) {
                        const uint32_t row = prefill ? run.row0 + count - 1u
                                                     : run.row0 + std::min(committed, count - 1u);
                        note_decision(*s, run.slot_index, row, tok_id, uint8_t(committed));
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
                        note_decision(*s, run.slot_index, row, tok_id, uint8_t(emitted_i));
                        sink.emit(*s,run.slot_index,tok_id);
                        ++emitted_i;
                        if (s->finished) break;
                    }
                    // A prefill stream has no planned decode record: its commits
                    // and callbacks go to the prefill census instead.
                    if (spec_telem_on) observed.publish();
                }