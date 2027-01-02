constexpr int kIndexSources[8] = {2, 8, 14, 20, 24, 28, 32, 36};
constexpr bool is_index_source(int layer) {
    for (int source : kIndexSources)
        if (layer == source) return true;
    return false;
}
constexpr int first_compact_index_layer() {
    int first = kLayers;
    for (int layer : kIndexSources)
        if (layer > kCandidateLayer && layer < first) first = layer;
    return first;
}
constexpr int kCompactIndexLayer = first_compact_index_layer();
constexpr bool index_sources_in_range() {
    for (int layer : kIndexSources)
        if (layer < 0 || layer >= kLayers) return false;
    return true;
}
static_assert(index_sources_in_range(), "kIndexSources must stay inside kLayers");
static_assert(kCandidateLayer < kLayers && is_index_source(kCandidateLayer),
              "kCandidateLayer must be an index source that writes candidate blocks");
static_assert(kCompactIndexLayer > kCandidateLayer && kCompactIndexLayer < kLayers &&
              is_index_source(kCompactIndexLayer),
              "kIndexSources must contain a compact index layer after kCandidateLayer");
constexpr unsigned yoco_cone_begin(unsigned layer, unsigned end) {
    const unsigned distance = (unsigned(kLayers) - layer) * unsigned(kWindow);
    const unsigned page = end / unsigned(kWindow) * unsigned(kWindow);
    return page > distance ? page - distance : 0;
}
static_assert([] {
    constexpr unsigned max_page = unsigned(kLayers + 1) * unsigned(kWindow);
    for (unsigned end = 0; end <= max_page; end += unsigned(kWindow))
        for (int layer : kIndexSources)
            if (layer > kCompactIndexLayer &&
                yoco_cone_begin(unsigned(kCompactIndexLayer), end) >
                    yoco_cone_begin(unsigned(layer), end))
                return false;
    return true;
}(), "later compact index cones must stay inside the earliest compact cone");
struct YocoPlan {
    struct Span { unsigned first, count; bool kv_only; };
    struct Spans {
        Span parts[2*(kPrefixTargets+2)]{};
        unsigned used = 0;
        const Span *begin() const { return parts; }
        const Span *end() const { return parts+used; }
        unsigned size() const { return used; }
        void add(unsigned first, unsigned stop, bool kv_only);
    };
    YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts = {});
    bool active() const { return size != 0; }
    static constexpr unsigned begin(unsigned layer, unsigned end) {
        return yoco_cone_begin(layer, end);
    }
    Spans spans(unsigned layer, unsigned base, unsigned count) const;
    // True when no compact index source will index step rows [row, row+count),
    // so the candidate blocks layer 20 writes for them have no reader this step.
    bool late_dead(unsigned row, unsigned count) const;
    Spans seeds(unsigned rows) const;
    Spans seed_padding(Span block) const;
private:
    unsigned p0, endpoints[kPrefixTargets+2]{}, size = 0;
};
YocoPlan::YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts) : p0(start) {
    if (!enabled || plan.slots.size() != 1 || plan.spec_verify || plan.n_image_rows) return;
    const auto &s = plan.slots.front();
    if (s.kind != 1 || !s.total_prompt_tokens || !(s.late_flags & HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS))
        return;
    endpoints[size++] = s.total_prompt_tokens;
    for (auto end : cuts) if (end > start) endpoints[size++] = end;
    if (prefix > start) endpoints[size++] = prefix;
    // A solo text prefill has at most one emitting row.
    for (auto &r : plan.rows) {
        if (r.kind) { size = 0; return; }
        if (r.flags & 2u) {
            if (size == std::size(endpoints)) { size = 0; return; }
            endpoints[size++] = r.abs_pos+1;
        }
    }
    for (unsigned i = 1; i < size; ++i)
        for (unsigned j = i; j && endpoints[j] < endpoints[j-1]; --j)
            std::swap(endpoints[j],endpoints[j-1]);
}
bool YocoPlan::late_dead(unsigned row, unsigned count) const {
    if (!active() || !count) return false;
    const unsigned lo = p0 + row, hi = lo + count;
    for (unsigned i = 0; i < size; ++i)
        if (hi > begin(kCompactIndexLayer, endpoints[i]) && lo < endpoints[i]) return false;
    return true;
}
void YocoPlan::Spans::add(unsigned first, unsigned stop, bool kv_only) {
    if (stop <= first) return;
    if (used) {
        auto &last = parts[used-1];
        if (last.first+last.count >= first && last.kv_only == kv_only) {
            last.count = std::max(last.count,stop-last.first);
            return;
        }
    }
    parts[used++] = {first,stop-first,kv_only};
}
YocoPlan::Spans YocoPlan::spans(unsigned layer, unsigned base, unsigned count) const {
    Spans out;
    if (!active() || layer <= kCandidateLayer) {
        out.add(base,base+count,false);
        return out;
    }
    unsigned cursor = p0+base, last = cursor+count;
    for (unsigned i = 0; i < size && cursor < last; ++i) {
        const unsigned end = std::min(last,endpoints[i]);
        if (end <= cursor) continue;
        const unsigned full = begin(layer,endpoints[i]);
        const unsigned window = full ? full-(kWindow-1) : 0;
        // Earlier full rows take precedence over overlapping KV-only work.
        if (cursor < full)
            out.add(std::max(cursor,window)-p0,std::min(full,end)-p0,true);
        out.add(std::max(cursor,full)-p0,end-p0,false);
        cursor = end;
    }
    return out;
}
