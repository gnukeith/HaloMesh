            auto dec_trace = [&](uint32_t row, uint32_t tok, uint32_t i) {
                const uint16_t acc = uint16_t(prefill ? 0u
                    : std::min<uint32_t>(i, count > 0u ? count - 1u : 0u));
                uint16_t fl = uint16_t(dec_cap::kSmpExplicit |
                                       (prefill ? uint16_t(dec_cap::kSmpPrefill) : 0u));
                const bool draft_row = !prefill && count > 1u && i + 1u < count;
                const bool draft_match = draft_row && tok == drafts[i];
                if (prefill) {
                    if (greedy)
                        return dec_cap::trace_greedy(row, tok, dec_cap::kPathGreedyPick, fl, acc);
                    return dec_cap::trace_sample_row(row, tok, sp.seed, sp.top_k, sp.top_p,
                                                     plan.step_id, s->seq_id, s->emitted,
                                                     e.cfg.rank, 0u, fl, acc);
                }
                if (greedy) {
                    const uint8_t path = count == 1u
                        ? dec_cap::kPathGreedyPick
                        : (i + 1u >= count ? dec_cap::kPathGreedyBonus
                                           : (draft_match ? dec_cap::kPathGreedyAccept
                                                          : dec_cap::kPathGreedyCorrect));
                    if (draft_row && !draft_match) fl |= dec_cap::kSmpRejected;
                    return dec_cap::trace_greedy(row, tok, path, fl, acc);
                }
                if (dec_sharded) return dec_cap::trace_sample_sharded(row, tok, fl, acc);
                if (count == 1u)
                    return dec_cap::trace_sample_row(row, tok, sp.seed, sp.top_k, sp.top_p,
                                                     plan.step_id, s->seq_id, s->emitted,
                                                     e.cfg.rank, 0u, fl, acc);
                if (vmode == SpecVerifyMode::OneHot) {
                    const uint8_t path = i + 1u >= count ? dec_cap::kPathSampleBonus
                                         : (draft_match ? dec_cap::kPathSampleAccept
                                                        : dec_cap::kPathSampleCorrect);
                    if (draft_row && !draft_match) fl |= dec_cap::kSmpRejected;
                    return dec_cap::trace_sample_row(row, tok, sp.seed, sp.top_k, sp.top_p,
                                                     plan.step_id, s->seq_id, s->emitted,
                                                     e.cfg.rank, path, fl, acc);
                }
                const bool bonus = i + 1u >= count;
                const uint8_t path = bonus ? dec_cap::kPathSampleBonus
                                    : (draft_match ? dec_cap::kPathSampleAccept
                                                   : dec_cap::kPathSampleResidual);
                const uint8_t draws = path == dec_cap::kPathSampleResidual ? 2u : 1u;
                if (draft_row && !draft_match) fl |= dec_cap::kSmpRejected;
                return dec_cap::trace_spec_draw(row, tok, sp.seed, plan.step_id, s->seq_id,
                                                s->emitted, path, draws, fl, acc);
            };
                if (!prefill && spec_telem_on) {
                    const uint32_t acc0 = sink.delivered_accepted;
                    const uint32_t ref0 = sink.delivered_refused;
                    const uint32_t sup0 = sink.delivered_suppressed;
                    const uint32_t una0 = sink.delivered_unattempted;
                    uint32_t committed = 0;
                    for (uint32_t tok_id : emitted_tokens) {
                        const uint32_t row = prefill ? run.row0 + count - 1u
                                                     : run.row0 + std::min(committed, count - 1u);
                        const dec_cap::SampleTrace tr =
                            dec_capture_on ? dec_trace(row, tok_id, committed)
                                           : dec_cap::SampleTrace{};
                        note_decision(*s, run.slot_index, row, tok_id, uint8_t(committed),
                                      dec_capture_on ? &tr : nullptr);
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
                        const dec_cap::SampleTrace tr =
                            dec_capture_on ? dec_trace(row, tok_id, emitted_i)
                                           : dec_cap::SampleTrace{};
                        note_decision(*s, run.slot_index, row, tok_id, uint8_t(emitted_i),
                                      dec_capture_on ? &tr : nullptr);
                        sink.emit(*s,run.slot_index,tok_id);
                        ++emitted_i;
                        if (s->finished) break;
                    }
                    // A prefill stream has no planned decode record: its commits
                    // and callbacks go to the prefill census instead.
                    if (spec_telem_on) observed.publish();
                }