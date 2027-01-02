uint32_t hm_rdma_tag_encode(uint8_t op, uint8_t slot, uint8_t chunk, uint16_t seq_low16) {
    return (static_cast<uint32_t>(op & kOpFieldMask) << 30) |
           (static_cast<uint32_t>(slot & kSlotFieldMask) << 22) |
           (static_cast<uint32_t>(chunk & kChunkFieldMask) << 16) |
           static_cast<uint32_t>(seq_low16);
}

void hm_rdma_tag_decode(uint32_t tag, uint8_t *op, uint8_t *slot, uint8_t *chunk,
                        uint16_t *seq_low16) {
    if (op) {
        *op = static_cast<uint8_t>((tag >> 30) & kOpFieldMask);
    }
    if (slot) {
        *slot = static_cast<uint8_t>((tag >> 22) & kSlotFieldMask);
    }
    if (chunk) {
        *chunk = static_cast<uint8_t>((tag >> 16) & kChunkFieldMask);
    }
    if (seq_low16) {
        *seq_low16 = static_cast<uint16_t>(tag & 0xffffu);
    }
}
