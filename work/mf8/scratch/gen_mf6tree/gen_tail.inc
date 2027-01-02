// GENERATED from src/mf6tree
// ---- forward completion tail ----
        verify_phase.stop();
        // Client callback time is not verify work. Remove it from the shared
        // batch verify scope (every slot, not just the first) and publish it
        // separately as callback_ms; the phase is never divided among slots.
        cb_time.flush();
        // Drafting reuses x_norm and logits. Consume every target row first.
        return finish();
