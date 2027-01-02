#line 1870 "engine.cpp"
        plan.slots.push_back(meta);
        if ((batch_verify && !slot.kind) || (slot.kind == 0 && batch.n_slots == 1 && slot.token_count == 1 &&
                             (s->sp.flags & 1u) && s->available_drafts() > 0)) {
            uint32_t count = batch_verify ? counts[si] :
                spec_verify_plan(s->available_drafts(), s->pending_drafts, start_pos,
                                 s->emitted, s->sp.max_tokens).rows;
            if (!count) return HM_ENGINE_E_CAPACITY;
            plan.spec_verify = 1;
            if (count == 1)
                plan.slots[slot_index].draft_source = 0;
            else if (s->suffix_hit && !meta.draft_source)
                plan.slots[slot_index].draft_source = HM_DRAFT_SOURCE_SUFFIX;
            plan.slots[slot_index].deferred = count > 1 && s->offer.count && !meta.draft_source;
            std::copy_n(s->pending_drafts, count-1, plan.spec_drafts+plan.rows.size());
            uint32_t tok0 = tokens[slot.token_offset];
            for (uint32_t k = 0; k < count; ++k) {
                RowPlan rp{};
                rp.seq_id = slot.seq_id;
                rp.abs_pos = start_pos + k;
                rp.token_id = (k == 0) ? tok0 : s->pending_drafts[k - 1];
                rp.kind = 0;
                rp.slot_index = slot_index;
                rp.image_embed_row = UINT32_MAX;
                rp.flags = 1u | 2u;
                plan.rows.push_back(rp);
            }
            plan.slots[slot_index].token_count = count;
