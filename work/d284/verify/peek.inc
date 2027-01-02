uint32_t hm_rdma_engine_peek_slot(const hm_rdma_engine_t *engine) {
    if (engine == nullptr || engine->cfg.slots == 0) {
        return UINT32_MAX;
    }
    return static_cast<uint32_t>(engine->next_seq % engine->cfg.slots);
}
