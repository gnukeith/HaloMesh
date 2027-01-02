// generated from pinned candidate/hip/index.hip lines 756-819 and forward.cpp lines 670-671
namespace {
template <bool Shared = false>
hm_status_t launch_index(hm_context c, hm_index p, unsigned *maxima, unsigned rows, bool waves10) {
    if (!valid(c) || !aligned(p.q, 2) || !aligned(p.weights, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.logits, 4) || !p.m || p.m > 65535 || !p.n || p.n > HM_CONTEXT_MAX ||
        (p.keys ? (!aligned(p.keys, 2) || p.pages.data)
                : (!valid_pages(p.pages) || p.n > HM_CONTEXT_MAX / ratio(p.pages))) ||
        (p.candidate_ids && (p.candidates || !aligned(p.candidate_ids, 4))))
        return HM_INVALID_ARGUMENT;
    unsigned width = score_width(p.n, p.candidate_ids != nullptr);
    if (maxima) {
        size_t bytes = size_t(p.m) * ((p.n + 7) / 8) * sizeof(unsigned);
        if (p.candidates || p.candidate_ids ||
            overlaps(maxima, bytes, p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, bytes, p.lengths, p.m * sizeof(unsigned)) ||
            overlaps(maxima, bytes, p.q, size_t(p.m) * 32 * HM_KEY_BYTES) ||
            overlaps(maxima, bytes, p.weights, size_t(p.m) * 32 * sizeof(float)) ||
            overlaps(maxima, bytes, p.keys, size_t(p.n) * HM_KEY_BYTES) ||
            overlaps(maxima, bytes, p.pages.data, size_t(p.pages.page_count) * HM_KV_PAGE_BYTES) ||
            overlaps(maxima, bytes, p.pages.table, size_t(p.pages.table_stride) * (Shared ? 1u : p.m) * 4))
            return HM_INVALID_ARGUMENT;
    }
    if (rows == 1 || p.candidates || (p.candidate_ids && width < 512)) {
        record_iu8(p, rows, width);
        return launched();
    }
    auto launch = [&]<unsigned Rows, unsigned MinWaves>() {
        dim3 grid((width + 63) / 64, (p.m + Rows - 1) / Rows);
        if (p.candidate_ids) {
            if constexpr (Rows == 16)
                record_tile<Rows, true, false, MinWaves, false>(p, grid);
            else
                record_tile<Rows, true, false, MinWaves, false>(p, grid);
        } else if (maxima)
            record_tile<Rows, false, true, MinWaves, Shared>(p, grid);
        else
            record_tile<Rows, false, false, MinWaves, false>(p, grid);
        return launched();
    };
    if (rows == 16) return launch.template operator()<16, 1>();
    if (rows == 4)
        return waves10 ? launch.template operator()<4, 10>() : launch.template operator()<4, 1>();
    return waves10 ? launch.template operator()<8, 10>() : launch.template operator()<8, 1>();
}

unsigned query_tile(unsigned m, bool compact) {
    if (!compact) return m <= 4 ? 4 : m <= 8 ? 8 : 16;
    return m <= 4 ? 4 : m < 16 ? 8 : 16;
}
} // namespace

hm_status_t hm_index_iu8(hm_context c, hm_index p) {
    return launch_index(c, p, nullptr, p.m == 1 ? 1 : query_tile(p.m, p.candidate_ids != nullptr),
                        true);
}
hm_status_t hm_index_iu8_with_maxima(hm_context c, hm_index p, unsigned *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index(c, p, maxima, query_tile(p.m, p.candidate_ids != nullptr), true);
}
hm_status_t hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {
    if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index<true>(c, p, maxima, query_tile(p.m, false), true);
}

static bool guard_shared(GuardEngine &e, const void *batch, bool compact) {
    const auto &plan = (e.owner ? e.owner : &e)->plan;
    const bool shared = !batch && !compact && plan.slots.size() == 1 && plan.slots.front().kind == 1;
    return shared;
}
