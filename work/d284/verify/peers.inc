struct InlinePeers {
    uint32_t next = 0, calls = 0;
    uint32_t fail_at = 0;
    unsigned rank = 1;
    bool reversed = false, corrupt = false;
    uint64_t purge = 0;
    hm_transport_status_t (*custom)(void *, hm_rdma_inline_exchange_t *, uint64_t) = nullptr;
    void *custom_ctx = nullptr;
    unsigned link(unsigned r) const { return unsigned(r > rank ? r-1 : r) ^ reversed; }
    static float score(unsigned r, unsigned i) {
        float v = float(i)-64.25f;
        if (!r && !(i%4)) return std::nextafter(v,-INFINITY);
        if (r == 2 && i%4 == 2) return std::nextafter(v,INFINITY);
        return v;
    }
    static unsigned token(unsigned r, unsigned i) {
        const unsigned start = split32_offset(kVocab,r);
        const unsigned end = r == 2 ? kVocab : split32_offset(kVocab,r+1);
        return i%17 ? start+i : end-1;
    }
};
