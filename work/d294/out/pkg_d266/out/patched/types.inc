struct TokenHistory {
    static constexpr uint32_t capacity = 65536;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void append(uint32_t token, bool index = true, bool capture_chain = false);
    // D266: full ordered [0,end) identity. chain_state: 0 unstarted/off,
    // 1 exact from pos 0, 2 origin unknown (late opt-in/partial ring).
    uint64_t chain_lo = 0, chain_hi = 0;
    uint64_t chain_owner = 0;
    uint8_t chain_state = 0;
    SeqState *view_owner = nullptr; // request view expires on committed append
    void reset_ring() {
        tokens.clear();
        previous.clear();
        latest.clear();
        end = begin = 0;
        key = 0;
        chain_lo = chain_hi = chain_owner = 0;
        chain_state = 0;
        view_owner = nullptr;
    }
    void scrub() {
        scrub_host_vec(tokens, false);
        scrub_host_vec(previous, false);
        scrub_host_vec(latest, false);
        end = begin = 0;
        chain_lo = chain_hi = chain_owner = 0;
        chain_state = 0;
        view_owner = nullptr;
        explicit_bzero(&key, sizeof(key));
    }
private:
    uint64_t key = 0;
    void grow(uint32_t slot, bool index);
};

struct PrefixScope {
    uint64_t owner = 0;
    bool *open = nullptr;
    PrefixScope() = default;
    explicit PrefixScope(uint64_t v) : owner(v) {}
    PrefixScope &operator=(uint64_t v) { owner = v; return *this; }
    void bind(uint64_t v) { owner = v; }
    void reopen() { if (open) *open = true; }
    void close() { if (open) *open = false; }
    uint64_t persistent() const { return owner; }
    operator uint64_t() const { return owner; }
    operator uint64_t() { return (open && !*open) ? 0 : owner; }
};

struct PrefixKey {
    PrefixScope scope;
    PrefixDigest digest{};
    PrefixKey() = default;
    explicit PrefixKey(uint64_t s) : scope(s) {}
    PrefixKey(uint64_t s, const PrefixDigest &d) : scope(s), digest(d) {}
    bool operator==(const PrefixKey &o) const {
        return scope.persistent() == o.scope.persistent() && digest == o.digest;
    }
};

struct PrefixCheckpoint {
    PrefixKey key;
    uint64_t used = 0;
    std::vector<uint32_t> pages;
    int64_t eng_hist[3] = {-1, -1, -1};
    uint32_t token_end = 0;
    std::vector<uint32_t> tail;
    // D266 opt-in full-history identity; zero unless synthetic capture is on
    // and the source history started from known pos 0 under the same owner.
    uint64_t hist_lo = 0, hist_hi = 0, hist_owner = 0;
    uint32_t hist_end = 0;
    uint8_t hist_valid = 0;
};
