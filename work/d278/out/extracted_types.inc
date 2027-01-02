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

struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = kEosId;
    uint32_t flags = 0;
};

struct PrefixKey {
    uint64_t scope = 0;
    PrefixDigest digest{};
    bool operator==(const PrefixKey &) const = default;
};

struct PrefixRequest {
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoPrefix;
    PrefixCuts cuts{};
    bool valid() const;
};

struct PrefixCheckpoint {
    PrefixKey key;
    uint64_t used = 0;
    std::vector<uint32_t> pages;
    int64_t eng_hist[3] = {-1, -1, -1};
    uint32_t token_end = 0;
    std::vector<uint32_t> tail;
};

struct RowPlan {
    uint32_t seq_id = 0;
    uint32_t abs_pos = 0;
    uint32_t token_id = 0;
    uint32_t kind = 0; /* 0 text, 1 start, 2 image, 3 newline, 4 end */
    uint32_t slot_index = 0;
    uint32_t image_embed_row = UINT32_MAX;
    uint32_t flags = 0; /* bit0 engram valid, bit1 emit logits, bit2 spec verify */
};

struct SlotMeta {
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    uint32_t token_count = 0;
    uint8_t kind = 0;
    uint8_t flags = 0;
    PrefixRequest prefix;
    SampleParams sp;
    uint32_t total_prompt_tokens = 0, late_flags = 0, draft_source = 0, prefix_start = 0;
    bool deferred = false;
};

struct StepPlan {
    uint64_t step_id = 0;
    uint64_t kv_generation = 0;
    PrefixPins prefix_pins{};
    bool pinned(unsigned id) const { return prefix_pins[id/64] & (uint64_t(1) << (id%64)); }
    void pin(unsigned id) { prefix_pins[id/64] |= uint64_t(1) << (id%64); }
    uint32_t flags = 0;
    uint32_t tree_lo = 0, tree_hi = 0;
    uint32_t n_image_rows = 0;
    uint32_t spec_verify = 0;
    uint32_t spec_replay = 0;
    // Each slot owns token_count - 1 drafts at its first row offset. The bonus row is unused.
    uint32_t spec_drafts[kSpecCompMaxRows] = {};
    std::vector<SlotMeta> slots;
    std::vector<RowPlan> rows;
    void clear() {
        rows.clear();
        slots.clear();
        prefix_pins = {};
        step_id = kv_generation = flags = tree_lo = tree_hi = 0;
        n_image_rows = spec_verify = spec_replay = 0;
        std::fill_n(spec_drafts,kSpecCompMaxRows,0);
    }
};

struct HeadRows {
    unsigned source[kMaxRows], offset[HM_STEP_MAX_SLOTS], size = 0;
    bool greedy = false;
    bool all_greedy = false;
    bool build(const StepPlan &plan) {
        size = 0;
        greedy = false;
        all_greedy = true;
        std::fill_n(offset,HM_STEP_MAX_SLOTS,UINT32_MAX);
        if (plan.slots.size() > HM_STEP_MAX_SLOTS || plan.rows.size() > kMaxRows) return false;
        for (unsigned r = 0; r < plan.rows.size(); ++r) {
            auto &row = plan.rows[r];
            if (!(row.flags & 2u)) continue;
            unsigned i = row.slot_index;
            if (i >= plan.slots.size()) return false;
            if (offset[i] == UINT32_MAX) offset[i] = size;
            else if (!plan.spec_verify) return false;
            source[size++] = r;
            const bool row_greedy = !(plan.slots[i].sp.temperature > 0.f);
            greedy |= row_greedy;
            all_greedy &= row_greedy;
        }
        all_greedy &= size > 0;
        return true;
    }
};

struct Run {
    uint32_t slot_index;
    uint32_t row0;
    uint32_t count;
    uint32_t p0;
    int seqslot;
};

struct Fabric {
    hm_rdma_engine_t *rdma = nullptr;
    bool connected = false;
    uint32_t node_id = 0;
    int peer_link[3] = {-1, -1, -1};
};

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
    // Census of the stream being emitted, counted at the moment each event
    // happens so no later failure can erase it. Null unless the call site armed
    // it, and only armed while telemetry is enabled.
    spec_telem::StreamCensus *stream = nullptr;
    void emit(SeqState &s, unsigned slot, uint32_t token);
};

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};
