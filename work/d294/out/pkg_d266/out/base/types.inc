struct TokenHistory {
    static constexpr uint32_t capacity = 65536;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void append(uint32_t token, bool index = true, bool capture_chain = false);
    uint64_t chain_lo = 0, chain_hi = 0; // D222 rolling prompt+commit identity
    void scrub() {
        scrub_host_vec(tokens, false);
        scrub_host_vec(previous, false);
        scrub_host_vec(latest, false);
        end = begin = 0;
        chain_lo = chain_hi = 0;
        explicit_bzero(&key, sizeof(key));
    }
private:
    uint64_t key = 0;
    void grow(uint32_t slot, bool index);
};

struct PrefixKey {
    uint64_t scope = 0;
    PrefixDigest digest{};
    bool operator==(const PrefixKey &) const = default;
};

struct PrefixCheckpoint {
    PrefixKey key;
    uint64_t used = 0;
    std::vector<uint32_t> pages;
    int64_t eng_hist[3] = {-1, -1, -1};
    uint32_t token_end = 0;
    std::vector<uint32_t> tail;
};
