struct TokenSink {
    Engine &engine;
    hm_token_cb_t callback;
    void *context;
    hm_engine_status_t status = HM_ENGINE_OK;
    void emit(SeqState &s, unsigned slot, uint32_t token);
};
