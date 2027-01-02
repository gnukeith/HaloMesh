static void engram_operand_slot(uint8_t *slot, size_t index, unsigned variant) {
    for (unsigned d = 0; d < 256; ++d) {
        unsigned m = variant == 1 ? 0u
                   : variant == 2 ? (d % 32 ? d % 7 : 126u)
                   : unsigned((index * 31u + d * 7u + (d >> 5) * 13u) % 120u);
        slot[d] = uint8_t(m | (((index + d) & 1u) << 7));
    }
    for (unsigned g = 0; g < 8; ++g)
        slot[256 + g] = uint8_t(variant == 1 ? 116u : 100u + ((index + g * 5u) % 20u));
    std::fill_n(slot + 264, 8, uint8_t(0));
}
