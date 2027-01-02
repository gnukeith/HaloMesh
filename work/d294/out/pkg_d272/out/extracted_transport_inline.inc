void hm_rdma_inline_init(hm_rdma_inline_state_t *state, uint32_t max_bytes) {
    if (state == nullptr) {
        return;
    }
    std::memset(state, 0, sizeof(*state));
    state->last_tag_seq = -1;
    state->max_bytes = max_bytes;
    for (uint32_t i = 0; i < 2; ++i) {
        state->mailbox_seq[i] = UINT64_MAX;
    }
}

hm_transport_status_t hm_rdma_inline_accept(
    hm_rdma_inline_state_t *state, uint32_t tag, uint32_t byte_len) {
    if (state == nullptr || byte_len == 0 || byte_len > HM_RDMA_INLINE_MAX_BYTES ||
        byte_len > state->max_bytes) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    uint8_t op = 0, slot = 0, chunk = 0;
    uint16_t seq16 = 0;
    hm_rdma_tag_decode(tag, &op, &slot, &chunk, &seq16);
    if (op != HM_RDMA_TAG_OP_INLINE || slot != 0 || chunk != 0) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    uint64_t seq = 0;
    int64_t next_last = 0;
    if (state->last_tag_seq < 0) {
        if (seq16 != 0) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        seq = 0;
        next_last = 0;
    } else {
        int64_t last = state->last_tag_seq;
        int64_t cand = (last & ~static_cast<int64_t>(0xffff)) | seq16;
        if (cand < last) {
            cand += 0x10000;
        }
        if (cand != last + 1) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        seq = static_cast<uint64_t>(cand);
        next_last = cand;
    }
    uint32_t mailbox = static_cast<uint32_t>(seq & 1u);
    if (state->mailbox_ready[mailbox] != 0) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    state->last_tag_seq = next_last;
    state->mailbox_seq[mailbox] = seq;
    state->mailbox_len[mailbox] = byte_len;
    state->mailbox_ready[mailbox] = 1;
    return HM_TRANSPORT_OK;
}

int hm_rdma_inline_ready(
    const hm_rdma_inline_state_t *state, uint64_t seq, uint32_t byte_len) {
    if (state == nullptr || byte_len == 0 || byte_len > state->max_bytes) {
        return 0;
    }
    uint32_t mailbox = static_cast<uint32_t>(seq & 1u);
    return state->mailbox_ready[mailbox] != 0 &&
                   state->mailbox_seq[mailbox] == seq &&
                   state->mailbox_len[mailbox] == byte_len
               ? 1
               : 0;
}

hm_transport_status_t hm_rdma_inline_consume(
    hm_rdma_inline_state_t *state, uint64_t seq) {
    if (state == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint32_t mailbox = static_cast<uint32_t>(seq & 1u);
    if (state->mailbox_ready[mailbox] == 0 || state->mailbox_seq[mailbox] != seq) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    state->mailbox_ready[mailbox] = 0;
    state->mailbox_seq[mailbox] = UINT64_MAX;
    state->mailbox_len[mailbox] = 0;
    return HM_TRANSPORT_OK;
}
