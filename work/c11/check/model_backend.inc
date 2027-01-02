// Model backend for the extracted coverage block. Host-side validation and the
// dispatch come from the pinned kernel source (generated_policy.inc), the row
// policy is the real locate() argument compiled as a function, and the score
// arithmetic is the repository's own CPU oracle.
namespace shared_index {

void require_device() {}

Outputs run(const Inputs &in, bool shared) {
    Outputs out;
    const unsigned width = (in.n + 7) / 8;
    const size_t score_count = size_t(in.m + 1) * in.n, peak_count = size_t(in.m + 1) * width;
    const size_t table_words = size_t(in.m) * in.stride + peak_count;
    std::vector<uint8_t> q(in.q), pool(in.pool), keys(in.keys), candidates(in.candidates);
    std::vector<float> weights(in.weights), logits(score_count, kPoisonScore);
    std::vector<unsigned> lengths(in.lengths), ids(in.candidate_ids),
        table(table_words + in.stride, 0), maxima(peak_count + 2, kPoisonWord), error(1, 0);
    std::copy(in.table.begin(), in.table.end(), table.begin());
    out.scores = logits;
    out.peaks.assign(peak_count, kPoisonWord);
    out.tokens.assign(size_t(in.m) * HM_TOP_TOKENS, kPoisonToken);
    out.mask.assign(size_t(in.m) * width, kPoisonMask);
    out.blocks.assign(size_t(in.m) * HM_TOP_BLOCKS, kPoisonWord);

    unsigned *maxima_p = maxima.data();
    switch (in.alias) {
    case Inputs::Alias::none: break;
    case Inputs::Alias::logits: maxima_p = reinterpret_cast<unsigned *>(logits.data()) + 1; break;
    case Inputs::Alias::lengths: maxima_p = lengths.data(); break;
    case Inputs::Alias::q: maxima_p = reinterpret_cast<unsigned *>(q.data() + 4); break;
    case Inputs::Alias::weights: maxima_p = reinterpret_cast<unsigned *>(weights.data()); break;
    case Inputs::Alias::pool: maxima_p = reinterpret_cast<unsigned *>(pool.data()); break;
    case Inputs::Alias::table_row0: maxima_p = table.data(); break;
    case Inputs::Alias::table_row1: maxima_p = table.data() + in.stride; break;
    }
    if (in.misaligned)
        maxima_p = reinterpret_cast<unsigned *>(reinterpret_cast<uint8_t *>(maxima.data()) + 1);

    hm_kv_pages pages = keys.empty()
        ? hm_kv_pages{pool.data(), table.data(), in.stride, in.page_count, in.source}
        : hm_kv_pages{};
    hm_index index{q.data(), keys.empty() ? nullptr : keys.data(), weights.data(), lengths.data(),
                   candidates.empty() ? nullptr : candidates.data(), logits.data(), in.m, in.n,
                   pages, ids.empty() ? nullptr : ids.data()};
    hm_context ctx{nullptr, error.data()};

    c11_launch = {};
    out.status = shared ? c11_entry::hm_index_iu8_shared_with_maxima(ctx, index, maxima_p)
                        : c11_entry::hm_index_iu8_with_maxima(ctx, index, maxima_p);
    out.launched = out.status == HM_OK;
    out.select_status = HM_OK;
    out.error = error[0];
    if (!out.launched) return out;

    auto reject = [&](hm_status_t code) {
        if (!error[0]) error[0] = unsigned(code);
    };
    // A launch that queued nothing leaves every output poisoned, exactly like
    // a device that never ran.
    if (!c11_launch.tiles && !c11_launch.legacy) return out;
    if (c11_launch.compact) fail("the model does not cover a compact dispatch");

    const bool Shared = c11_launch.shared;
    auto row_index = c11_launch.legacy ? c11_row_index_single
                                       : c11_launch.rows == 16 ? c11_row_index_v2
                                                               : c11_row_index_legacy;
    for (unsigned r = 0; r < in.m; ++r) {
        unsigned len = lengths[r];
        if (len > in.n) reject(HM_INVALID_ARGUMENT);
        len = std::min(len, in.n);
        const unsigned row = row_index(Shared, r);
        std::vector<float> line(in.n, -INFINITY);
        for (unsigned start = 0; start < len; start += 64) {
            // The tile kernels locate once per 64-key slice; the single-row
            // kernel locates per position and never emits maxima.
            if (!index.keys && !c11_launch.legacy) {
                hm::PageRow slice;
                if (!hm::locate(pages, row, start, slice)) {
                    reject(HM_INVALID_ARGUMENT);
                    continue;
                }
            }
            for (unsigned i = start; i < std::min(len, start + 64); ++i) {
                const uint8_t *key = index.keys ? index.keys + size_t(i) * HM_KEY_BYTES : nullptr;
                if (!key) {
                    hm::PageRow at;
                    if (!hm::locate(pages, row, i, at)) {
                        reject(HM_INVALID_ARGUMENT);
                        continue;
                    }
                    key = pool.data() + at.key;
                }
                line[i] = ref::index(q.data() + size_t(r) * 32 * HM_KEY_BYTES, key,
                                     weights.data() + r * 32);
            }
        }
        std::copy(line.begin(), line.end(), out.scores.begin() + size_t(r) * in.n);
        if (!c11_launch.emit) continue;
        for (unsigned i = 0; i < width; ++i)
            out.peaks[size_t(r) * width + i] = hm::block_key(line.data(), i, len);
        // The selector writes the whole row: -1 and UINT32_MAX padding included.
        std::fill_n(out.tokens.begin() + size_t(r) * HM_TOP_TOKENS, HM_TOP_TOKENS, -1);
        std::fill_n(out.mask.begin() + size_t(r) * width, width, uint8_t(0));
        std::fill_n(out.blocks.begin() + size_t(r) * HM_TOP_BLOCKS, HM_TOP_BLOCKS, UINT32_MAX);
        auto best = ref::best(line, HM_TOP_TOKENS);
        std::copy(best.begin(), best.end(), out.tokens.begin() + size_t(r) * HM_TOP_TOKENS);
        auto selected = ref::blocks(line, len);
        std::copy(selected.begin(), selected.end(), out.mask.begin() + size_t(r) * width);
        unsigned cursor = r * HM_TOP_BLOCKS;
        for (unsigned i = 0; i < width; ++i)
            if (selected[i]) out.blocks[cursor++] = i;
    }
    out.error = error[0];
    return out;
}

} // namespace shared_index
