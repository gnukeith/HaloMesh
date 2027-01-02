    for (uint32_t r = 0; r < rows; ++r) {
        if (!(plan.rows[r].flags & 2u)) continue;
        SeqState *s = e.slot_seq[row_seqslot[r]];
        if (!s) return HM_ENGINE_E_PROTOCOL;
        step_profile::StageScope sample_prof(step_prof(e), step_profile::Stage::Sampling,
                                             e.stream);
        const SampleParams &sp = s->sp;
        unsigned index = head.offset[plan.rows[r].slot_index];
        uint32_t token = 0;
        if (spec_greedy(sp)) token = picks[index];
        else {
            st = projection.sample(index,*s,s->emitted,&token);
            if (st != HM_ENGINE_OK) return st;
        }
        // The batched greedy readback already checked the stream error word
        // before any callback. Only sampled rows may have queued more work.
        if (!spec_greedy(sp)) {
            st = check_device_error(e);
            if (st != HM_ENGINE_OK) return st;
        }
        const auto &meta = plan.slots[plan.rows[r].slot_index];
        const bool track = !meta.kind && spec_telem_on;
        uint32_t telemetry_slot = 0;
        if (spec_telem_on) {
            telemetry_slot = s->slot >= 0 && uint32_t(s->slot) < spec_telem::kMaxSlots
                                 ? uint32_t(s->slot)
                                 : std::numeric_limits<uint32_t>::max();
            observed.arm(telemetry_slot, s->alloc_gen, meta.kind != 0);
        }
        const uint32_t acc0 = track ? sink.delivered_accepted : 0u;
        const uint32_t ref0 = track ? sink.delivered_refused : 0u;
        const uint32_t sup0 = track ? sink.delivered_suppressed : 0u;
        const uint32_t una0 = track ? sink.delivered_unattempted : 0u;
        if (spec_telem_on) {
            dec_cap::SampleTrace tr;
            if (dec_capture_on) {
                uint16_t fl = uint16_t(dec_cap::kSmpExplicit |
                                       (meta.kind == 1 ? uint16_t(dec_cap::kSmpPrefill) : 0u));
                if (spec_greedy(sp))
                    tr = dec_cap::trace_greedy(r, token, dec_cap::kPathGreedyPick, fl);
                else
                    tr = dec_cap::trace_sample_row(r, token, sp.seed, sp.top_k, sp.top_p,
                                                   plan.step_id, s->seq_id, s->emitted,
                                                   e.cfg.rank, 0u, fl);
            }
            note_decision(*s, plan.rows[r].slot_index, r, token, 0u,
                          dec_capture_on ? &tr : nullptr);
        }
        sink.emit(*s,plan.rows[r].slot_index,token);
        if (track) {
            spec_telem::TokenDelivery delivery;
            delivery.accepted = sink.delivered_accepted - acc0;
            delivery.refused = sink.delivered_refused - ref0;
            delivery.suppressed = sink.delivered_suppressed - sup0;
            delivery.unattempted = sink.delivered_unattempted - una0;
            if (e.spec_telemetry.complete_plain(telemetry_slot, 1u, false, s->alloc_gen,
                                                &delivery))
                observed.complete();
            else
                observed.publish();  // no planned record: keep the facts anyway
        } else if (spec_telem_on) {
            // A prefill row has no planned decode record: its commit and its
            // callback go to the prefill census instead.
            observed.publish();
        }
        if (!meta.kind) s->observe(1, 1);
        if (!plan.spec_replay && batch_draft && (sp.flags & 1u) && !s->finished &&
            (meta.kind == 0 || meta.kind == 1)) {
            if (meta.kind == 0) {
                if (pending >= kSpecSlots) return HM_ENGINE_E_PROTOCOL;
                requests[pending++] = {s,token};
            } else if (pending < kSpecSlots) {
                requests[pending++] = {s,token};
                ++prefill_ready;
            }
        }
    }