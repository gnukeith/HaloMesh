struct TokenSink {
    Engine &engine;
    hm_token_cb_t callback;
    void *context;
    hm_engine_status_t status = HM_ENGINE_OK;
    // F12 delivery census. The caller counts model commits; these count what the
    // client callback did with them. A non-zero callback return latches
    // `status`, so later commits are still committed but their callbacks are
    // suppressed. No allocation, no logging, no reordering.
    uint32_t delivered_accepted = 0;
    uint32_t delivered_refused = 0;
    uint32_t delivered_suppressed = 0;
    uint32_t delivered_unattempted = 0;
    uint64_t callback_ns = 0; // wall time inside client callbacks only
    void emit(SeqState &s, unsigned slot, uint32_t token);
};
