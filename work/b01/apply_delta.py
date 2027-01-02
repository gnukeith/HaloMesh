"""B01 candidate-delta applier. Writes scratch/b from scratch/a and emits
candidate_delta.patch. Fails loudly if any context does not match exactly.

Shipped delta = Delta A (decode-window accounting, 3 hunks) and Delta C
(un-latch prefill_mixed, 2 hunks).  The FFDC scheduling rewrite is NOT shipped;
its helpers were removed so the delta adds no dead code."""


def sub(text, old, new, tag):
    if text.count(old) != 1:
        raise SystemExit(f"{tag}: expected exactly 1 match, got {text.count(old)}")
    return text.replace(old, new)


fp = "scratch/b/control-plane/src/ffi.rs"
f = open(fp).read()

f = sub(f, """        let n_decodes = self.decode_indices.len();
        self.batch.reset(step_id, n_decodes, n_decodes);""",
"""        let n_decodes = self.decode_indices.len();
        // B01 A: a pure decode step must advance every decode window. Without
        // this, a pure decode step that follows a mixed step carries a different
        // step id from the last begin_step, so record_if_active is a no-op and
        // the adaptive path cannot observe its own late replacements.
        for &index in &self.decode_indices {
            active[index].window.begin_step(step_id);
        }
        self.batch.reset(step_id, n_decodes, n_decodes);""", "delta-a1")

f = sub(f, """            if cold.is_some() && active[seq_index].terminal.is_none() {
                active[seq_index].window.record(Instant::now(), step_tokens);
            }""",
"""            // B01 A: record regardless of whether an adaptive primary exists.
            if active[seq_index].terminal.is_none() {
                active[seq_index].window.record(Instant::now(), step_tokens);
            }""", "delta-a2")

f = sub(f, """        } else {
            let seq = &active[chosen];
            let remaining = seq.total.saturating_sub(seq.prefill_offset);
            // Keep ring room for every decode slot token in the same staging call.
            let ring_cap = HM_STEP_PREFILL_RING_TOKENS.saturating_sub(n_decode).max(1);
            let cap = self
                .budget_chunk(remaining.min(ring_cap))
                .min((seq.job.request.prefill_chunk as usize).max(1));
            (chosen, remaining.min(cap).max(1))
        };""",
"""        } else {
            // B01 A: advance the decode windows on every mixed step, not only
            // when an adaptive primary exists.
            for &i in &self.decode_indices {
                active[i].window.begin_step(self.next_step_id);
            }
            let seq = &active[chosen];
            let remaining = seq.total.saturating_sub(seq.prefill_offset);
            // Keep ring room for every decode slot token in the same staging call.
            let ring_cap = HM_STEP_PREFILL_RING_TOKENS.saturating_sub(n_decode).max(1);
            let cap = self
                .budget_chunk(remaining.min(ring_cap))
                .min((seq.job.request.prefill_chunk as usize).max(1));
            (chosen, remaining.min(cap).max(1))
        };""", "delta-a3")

f = sub(f, """        let full_chunk = !has_decode && !active[chosen].prefill_mixed && use_ring;""",
"""        // B01 C (optional): a sequence that entered mixed mode may return to
        // large solo chunks once no decoder is active. The latch existed to
        // protect YOCO, so YOCO is additionally gated on prefill_offset == 0.
        let full_chunk = !has_decode && use_ring;""", "delta-c1")

f = sub(f, """        let can_yoco = active[chosen].prefill_yoco
            || (full_chunk""",
"""        let can_yoco = active[chosen].prefill_yoco
            || (full_chunk
                && active[chosen].prefill_offset == 0""", "delta-c2")

open(fp, "w").write(f)
print("edits applied")
