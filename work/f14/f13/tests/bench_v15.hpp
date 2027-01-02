void local_selection_bench(Bench &b, unsigned n) {
    constexpr unsigned m = 64;
    unsigned width = (n + 7) / 8;
    vector<unsigned> lengths(m), kept(m * HM_TOP_BLOCKS, UINT32_MAX);
    vector<int> want(m * HM_TOP_TOKENS, -1);
    vector<uint8_t> mask(m * width);
    vector<float> scores(m * n, -INFINITY);
    for (unsigned r = 0; r < m; ++r) {
        lengths[r] = r < 2 ? r : n - r % 13;
        vector<float> row(n, -INFINITY);
        for (unsigned i = 0; i < lengths[r]; ++i)
            if (i % 37) row[i] = r % 4 ? float(int(rng() % 17) - 8) : (i % 2 ? -0.f : 0.f);
        std::copy(row.begin(), row.end(), scores.begin() + r * n);
        auto tokens = ref::best(row, HM_TOP_TOKENS);
        std::copy(tokens.begin(), tokens.end(), want.begin() + r * HM_TOP_TOKENS);
        auto blocks = ref::blocks(row, lengths[r]);
        std::copy(blocks.begin(), blocks.end(), mask.begin() + r * width);
        unsigned dst = r * HM_TOP_BLOCKS;
        for (unsigned i = 0; i < width; ++i)
            if (blocks[i]) kept.at(dst++) = i;
    }
    size_t bytes = hm_select_scratch_bytes(m, n, 0);
    Buffer<unsigned> scratch(bytes / 4), len(lengths), blocks(kept.size());
    Buffer<uint8_t> selected(mask.size());
    Buffer<int> out(want.size());
    Buffer<float> x(scores);
    hm_selection p{x.p, len.p, nullptr, out.p, selected.p, blocks.p, m, n, scratch.p, bytes};
    b.run("select_tiled", m, n, HM_TOP_TOKENS,
          4 * (x.size + len.size + out.size + blocks.size) + selected.size, 0,
          [&] { return hm_select_tiled(b.ctx, p); }, [&](Errors &e) {
              e.exact(out.read(), want);
              e.exact(selected.read(), mask);
              e.exact(blocks.read(), kept);
          });
}

void compact_index_bench(Bench &b, unsigned m, unsigned n) {
    unsigned width = std::min(n, unsigned(HM_CANDIDATE_KEYS)), pages = (n + 63) / 64;
    vector<unsigned> ids(m * HM_TOP_BLOCKS, UINT32_MAX), lengths(m), table(m * pages);
    vector<uint8_t> pool(size_t(pages) * HM_KV_PAGE_BYTES, 255), q(m * 32 * HM_KEY_BYTES);
    vector<float> weights(m * 32);
    auto fill = [&](uint8_t *v) {
        for (int i = 0; i < 64; ++i) v[i] = rng();
        for (int i = 64; i < 68; ++i) v[i] = 124 + rng() % 2;
    };
    auto key = [&](unsigned i) {
        return pool.data() + size_t(i / 64) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
               i % 64 * HM_KEY_BYTES;
    };
    for (unsigned i = 0; i < pages * 64; ++i) fill(key(i));
    for (unsigned h = 0; h < weights.size(); ++h) {
        fill(q.data() + h * HM_KEY_BYTES);
        weights[h] = (int(rng() % 3) - 1) / 32.f;
    }
    // With these dyadic scales and weights, every partial sum fits
    // exactly in FP32, independent of the CPU and GPU reduction trees.
    vector<float> want(size_t(m) * width, -INFINITY);
    vector<int> tokens(m * HM_TOP_TOKENS, -1);
    for (unsigned r = 0; r < m; ++r) {
        lengths[r] = m != 64 && !r ? 0 : n - r % 7;
        for (unsigned i = 0; i < pages; ++i) table[r * pages + i] = (i + r / 5) % pages;
        unsigned count = 0;
        vector<float> row(n, -INFINITY);
        for (unsigned block = 0; 8 * block < lengths[r] && count < HM_TOP_BLOCKS; ++block) {
            if (m != 64 && (block + r) % 3 == 0) continue;
            ids[r * HM_TOP_BLOCKS + count] = block;
            for (unsigned j = 0; j < 8 && 8 * block + j < lengths[r]; ++j) {
                unsigned pos = 8 * block + j;
                auto *k = key(table[r * pages + pos / 64] * 64 + pos % 64);
                row[pos] = ref::index(&q[r * 32 * HM_KEY_BYTES], k, &weights[r * 32]);
                want[r * width + count * 8 + j] = row[pos];
            }
            ++count;
        }
        auto best = ref::best(row, HM_TOP_TOKENS);
        std::copy(best.begin(), best.end(), tokens.begin() + r * HM_TOP_TOKENS);
    }
    Buffer<uint8_t> data(pool), dq(q);
    Buffer<unsigned> map(table), len(lengths), candidates(ids);
    Buffer<float> dw(weights), out(want.size());
    hm_kv_pages history{data.p, map.p, pages, pages, HM_SOURCE_2};
    hm_index p{dq.p, nullptr, dw.p, len.p, nullptr, out.p, m, n, history, candidates.p};
    size_t bytes = q.size() + n * HM_KEY_BYTES +
                   4 * (out.size + map.size + len.size + dw.size + ids.size());
    b.run(m == 64 ? "index_compact_m64" : "index_compact_mixed", m, width, 128, bytes, 0,
          [&] { return hm_index_iu8(b.ctx, p); }, [&](Errors &) {
              if (std::memcmp(out.read().data(), want.data(), want.size() * sizeof(float)))
                  fail("compact index disagrees with CPU");
          });
    size_t size = hm_select_scratch_bytes(m, n, 1);
    Buffer<unsigned> scratch(size / 4);
    Buffer<int> positions(tokens.size());
    check(hm_select_tiled(b.ctx, {out.p, len.p, candidates.p, positions.p, nullptr, nullptr,
                                  m, n, scratch.p, size}));
    if (positions.read() != tokens || b.error.read()[0]) fail("compact absolute positions");
    // Arbitrary head weights must retain the original wave reduction,
    // including cancellation, even with different IDs and page maps.
    Buffer<float> arbitrary(random_floats(m * 32)), reference(out.size);
    p.weights = arbitrary.p;
    for (unsigned r = 0; r < m; ++r) {
        auto one = p;
        one.m = 1;
        one.q += r * 32 * HM_KEY_BYTES;
        one.weights += r * 32;
        one.lengths += r;
        one.logits = reference.p + size_t(r) * width;
        one.pages.table += r * pages;
        one.candidate_ids += r * HM_TOP_BLOCKS;
        check(hm_index_iu8(b.ctx, one));
    }
    check(hm_index_iu8(b.ctx, p));
    if (std::memcmp(out.read().data(), reference.read().data(), out.size * sizeof(float)) ||
        b.error.read()[0])
        fail("compact index disagrees with one-row reduction");
    ids[HM_TOP_BLOCKS + 1] = ids[HM_TOP_BLOCKS];
    Buffer<unsigned> invalid(ids);
    p.candidate_ids = invalid.p;
    check(hm_index_iu8(b.ctx, p));
    device_error(b, HM_INVALID_ARGUMENT);
}

void bench_v15(Bench &b) {
    for (unsigned m : {9, 12, 16, 24, 32, 36}) {
        prefill_bench(b, m, 1280, 5120);
        prefill_bench(b, m, 12288, 1280);
        prefill_bench(b, m, 5120, 3072);
        prefill_bench(b, m, 384, 5120);
    }
    for (unsigned m : {24, 32, 36}) strided_fp8_bench(b, m, 3, 1024, 4096);
    for (unsigned m : {17, 33, 48}) {
        strided_fp8_bench(b, m, 2, 35, 96);
        prefill_bench(b, m, 35, 80);
    }
    strided_fp8_bench(b, 33, 1, 4096, 160);
    packed_fp8_bench(b, 36, 2, 35, 512);
    for (unsigned n : {4096, 16384, 16385, 65539}) local_selection_bench(b, n);
    compact_index_bench(b, 19, 259);
    compact_index_bench(b, 19, 32771);
    compact_index_bench(b, 64, 16384);
    dedup_bench(b, 10, 18);
    for (unsigned m : {2, 8, 16, 24, 32}) dedup_bench(b, m);
}
