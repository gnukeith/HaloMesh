// Device parity checks run by the standalone benchmark on its target GPU.
void page_check(Bench &b) {
    // Two independent histories. Only the requested rows are initialized.
    vector<unsigned> table{3, 0, 1, 2}, positions{127, 128}, lengths{128, 129};
    Buffer<unsigned> map(table), pos(positions), len(lengths);
    Buffer<uint8_t> pool(4 * HM_KV_PAGE_BYTES);
    hm_kv_pages pages{pool.p, map.p, 2, 4, HM_SOURCE_20};
    vector<hm_bf16> x(1024, ref::bf(1)), k(256, ref::bf(2));
    std::fill_n(x.begin(), 512, ref::bf(-1));
    Buffer<hm_bf16> dx(x), dk(k);
    check(hm_kv_pack_pages(b.ctx, pages, pos.p, dx.p, dk.p, 2));
    auto raw = pool.read();
    vector<hm_bf16> decoded(1024), decoded_key(256);
    for (unsigned r = 0; r < 2; ++r) {
        uint8_t row[356];
        ref::kv(x.data() + 512 * r, k.data() + 128 * r, row, decoded.data() + 512 * r,
                decoded_key.data() + 128 * r);
        unsigned offset = (r ? 2 : 3) * 113920, slot = r ? 192 : 319;
        if (!std::equal(row, row + 288, raw.data() + offset + slot * 288) ||
            !std::equal(row + 288, row + 356, raw.data() + offset + 92160 + slot * 68))
            fail("paged cache bytes");
    }
    vector<int> selected(130, -1);
    selected[64] = 127;
    selected[129] = 128;
    vector<hm_bf16> query(1024);
    query[0] = ref::bf(1.e35f);
    vector<float> sink{-1.e36f};
    Buffer<hm_bf16> q(query), scratch(130 * 512);
    Buffer<int> ids(selected);
    Buffer<float> ds(sink);
    Buffer<uint8_t> out(2 * HM_WINDOW_BYTES);
    hm_attention a{
        q.p, nullptr, ids.p, pos.p, ds.p, nullptr, out.p,     2,
        1,   129,     65,    20,    0,    pages,   scratch.p, scratch.size * sizeof(hm_bf16)};
    check(hm_sparse_mla(b.ctx, a));
    auto got = out.read();
    for (unsigned r = 0; r < 2; ++r) {
        int zero = 0;
        hm_attention flat{query.data() + 512 * r,
                          decoded.data() + 512 * r,
                          &zero,
                          &positions[r],
                          sink.data(),
                          nullptr,
                          nullptr,
                          1,
                          1,
                          1,
                          1,
                          20,
                          0,
                          {},
                          nullptr,
                          0};
        auto expected = ref::attention(flat);
        if (!std::equal(expected.begin(), expected.end(), got.data() + r * HM_WINDOW_BYTES))
            fail("packed attention mismatch");
    }
    // The same sparse pages and empty first tile with one full and one
    // partial WMMA head group must reproduce the scalar output per head.
    constexpr unsigned heads = 24;
    vector<hm_bf16> multi(2 * heads * 512);
    for (unsigned h = 0; h < heads; ++h) multi[h * 512] = query[0];
    Buffer<hm_bf16> many(multi);
    Buffer<float> sinks(vector<float>(heads, sink[0]));
    Buffer<uint8_t> packed(2 * heads * HM_WINDOW_BYTES);
    a.q = many.p;
    a.sink = sinks.p;
    a.output = packed.p;
    a.heads = heads;
    check(hm_sparse_mla(b.ctx, a));
    auto result = packed.read();
    for (unsigned h = 0; h < 2 * heads; ++h) {
        auto *row = got.data() + (h / heads) * HM_WINDOW_BYTES;
        if (!std::equal(row, row + HM_WINDOW_BYTES, result.data() + h * HM_WINDOW_BYTES))
            fail("multi-head packed attention mismatch");
    }
    // Only one key is reachable in the second row's last block. The dense
    // mask and causal guard must exclude every other poisoned scale.
    vector<uint8_t> mask(17);
    mask.back() = 1;
    vector<uint8_t> iq(32 * 68, 0x22);
    for (unsigned h = 0; h < 32; ++h) std::fill_n(iq.data() + h * 68 + 64, 4, 127);
    Buffer<uint8_t> mq(mask), dq(iq);
    Buffer<float> weights(vector<float>(32, 1.f)), logits(136);
    pages.table += 2;
    hm_index p{dq.p, nullptr, weights.p, len.p + 1, mq.p, logits.p, 1, 136, pages, nullptr};
    check(hm_index_iu8(b.ctx, p));
    auto scores = logits.read();
    for (unsigned i = 0; i < scores.size(); ++i)
        if (scores[i] != (i == 128 ? 32.f * 128 * 2 : -INFINITY)) fail("masked page score");
    if (b.error.read()[0]) fail("padding poisoned a valid history");

    Buffer<hm_bf16> huge(vector<hm_bf16>(512, ref::bf(1.e30f)));
    check(hm_compress(b.ctx, huge.p, nullptr, dx.p, scratch.p, 1, 1, 1.e-6f));
    if (b.error.read()[0] != HM_NONFINITE) fail("accepted infinite compressor norm");
    check(hipMemset(b.error.p, 0, sizeof(unsigned)));
}

void selection_check(Bench &b) {
    constexpr unsigned n = 2051;
    vector<float> x(2 * n, -INFINITY);
    for (unsigned i = 0; i < n; i += 4) x[i] = i % 8 ? -0.f : 0.f;
    x[n - 1] = 1;
    x[n] = -1;
    x[n + 1] = NAN;
    Buffer<float> scores(x);
    Buffer<unsigned> lengths(vector<unsigned>{n, 1}), blocks(4096);
    Buffer<int> ids(1024);
    size_t bytes = hm_select_scratch_bytes(2, n, 0);
    Buffer<unsigned> scratch(bytes / 4);
    hm_selection s{scores.p, lengths.p, nullptr, ids.p, nullptr, blocks.p, 2, n, scratch.p, bytes};
    check(hm_select_tiled(b.ctx, s));
    if (b.error.read()[0]) fail("unreachable NaN rejected");
    auto expected = ref::best(vector<float>(x.begin(), x.begin() + n), 512);
    expected.push_back(0);
    expected.resize(1024, -1);
    Errors e;
    e.exact(ids.read(), expected);
    auto kept = blocks.read();
    if (kept[2048] != 0 ||
        !std::all_of(kept.begin() + 2049, kept.end(), [](unsigned id) { return id == UINT32_MAX; }))
        fail("short row block padding");
    Buffer<unsigned> invalid(vector<unsigned>{n, 2});
    s.lengths = invalid.p;
    check(hm_select_tiled(b.ctx, s));
    if (b.error.read()[0] != HM_NONFINITE) fail("accepted reachable NaN");
    check(hipMemset(b.error.p, 0, sizeof(unsigned)));
}

void long_index_bench(Bench &b) {
    constexpr unsigned n = HM_CONTEXT_MAX, len = n, pages = n / 128;
    vector<unsigned> table(pages);
    vector<uint8_t> pool(size_t(pages) * HM_KV_PAGE_BYTES, 0xff), q(32 * 68);
    vector<float> scores(n, -INFINITY);
    for (unsigned h = 0; h < 32; ++h) {
        q[68 * h] = 2;
        std::fill_n(q.data() + 68 * h + 64, 4, 127);
    }
    for (unsigned i = 0; i < pages; ++i) table[i] = (i * 17) % pages;
    for (unsigned i = 0; i < len; ++i) {
        size_t offset = size_t(table[i / 128]) * 113920 + 92160 + 68 * (192 + i % 128);
        auto *key = pool.data() + offset;
        std::fill_n(key, 64, 0);
        std::fill_n(key + 64, 4, 127);
        key[0] = i >= n - 8 ? 0 : (i / 8 + i / 1024) % 8;
        scores[i] = 32 * ref::e2(key[0]);
    }
    Buffer<uint8_t> data(pool), dq(q);
    Buffer<unsigned> map(table), lengths(vector<unsigned>{len}), blocks(2048);
    Buffer<float> weights(vector<float>(32, 1.f)), logits(n), compact(HM_CANDIDATE_KEYS);
    Buffer<int> ids(512);
    size_t bytes = hm_select_scratch_bytes(1, n, 0);
    Buffer<unsigned> scratch(bytes / 4);
    hm_kv_pages history{data.p, map.p, pages, pages, HM_SOURCE_20};
    hm_index p{dq.p, nullptr, weights.p, lengths.p, nullptr, logits.p, 1, n, history, nullptr};
    hm_selection s{logits.p, lengths.p, nullptr, ids.p, nullptr, blocks.p, 1, n, scratch.p, bytes};
    auto run = [&] {
        check(hm_index_iu8(b.ctx, p));
        return hm_select_tiled(b.ctx, s);
    };
    auto mask = ref::blocks(scores, len);
    vector<unsigned> expected;
    for (unsigned i = 0; i < mask.size(); ++i)
        if (mask[i]) expected.push_back(i);
    b.run("index_l20", 1, n, 128, 68 * len + q.size() + 4 * (pages + 33 + 512 + 2048), 0, run,
          [&](Errors &e) {
              e.exact(ids.read(), ref::best(scores, 512));
              e.exact(blocks.read(), expected);
              if (logits.read() != scores) fail("long index scores");
          });
    for (unsigned i = 0; i < len; ++i) scores[i] = mask[i / 8] ? -scores[i] : -INFINITY;
    Buffer<float> next(vector<float>(32, -1.f));
    p.candidate_ids = blocks.p;
    p.weights = next.p;
    p.logits = compact.p;
    s = {compact.p, lengths.p, blocks.p, ids.p, nullptr, nullptr, 1, n, scratch.p, bytes};
    b.run("index_compact", 1, n, 128, 68 * HM_CANDIDATE_KEYS + q.size() + 4 * (33 + 2048 + 512), 0,
          run, [&](Errors &e) { e.exact(ids.read(), ref::best(scores, 512)); });
}

// Compare with the same device's original one-row reduction, including
// cancellation, partial tiles and rows whose logical pages differ.
void index_variants(Bench &, hm_index, Buffer<float> &, Buffer<float> &, Buffer<unsigned> &,
                    Buffer<unsigned> &, Buffer<int> &, size_t);

void tiled_index_bench(Bench &b, unsigned m, unsigned n, bool mixed = false, bool variants = false) {
    unsigned pages = (n + 127) / 128;
    vector<unsigned> table(m * pages), lengths(m);
    vector<uint8_t> pool(size_t(pages) * HM_KV_PAGE_BYTES), q(m * 32 * HM_KEY_BYTES);
    vector<float> weights(m * 32);
    auto fill = [&](uint8_t *key) {
        for (unsigned i = 0; i < 64; ++i) key[i] = rng();
        for (unsigned i = 64; i < 68; ++i) key[i] = 122 + rng() % 7;
    };
    for (unsigned i = 0; i < pages * 128; ++i)
        fill(pool.data() + size_t(i / 128) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
             (192 + i % 128) * HM_KEY_BYTES);
    for (unsigned i = 0; i < weights.size(); ++i) {
        fill(q.data() + i * HM_KEY_BYTES);
        weights[i] = (int(rng() % 65535) - 32767) * 1.e-6f;
    }
    for (unsigned r = 0; r < m; ++r) {
        lengths[r] = mixed && r % 5 == 0 ? 0 : n - r;
        for (unsigned i = 0; i < pages; ++i)
            table[r * pages + i] = (i + (mixed ? r : 0)) % pages;
    }
    Buffer<uint8_t> data(pool), dq(q);
    Buffer<unsigned> map(table), len(lengths), blocks(m * HM_TOP_BLOCKS);
    Buffer<float> dw(weights), scores(size_t(m) * n), reference(scores.size);
    Buffer<int> ids(m * HM_TOP_TOKENS);
    hm_kv_pages history{data.p, map.p, pages, pages, HM_SOURCE_20};
    hm_index p{dq.p, nullptr, dw.p, len.p, nullptr, scores.p, m, n, history, nullptr};
    auto single = [&] {
        for (unsigned r = 0; r < m; ++r) {
            auto row = p;
            row.m = 1;
            row.q += r * 32 * HM_KEY_BYTES;
            row.weights += r * 32;
            row.lengths += r;
            row.pages.table += r * pages;
            row.logits = reference.p + size_t(r) * n;
            check(hm_index_iu8(b.ctx, row));
        }
        return HM_OK;
    };
    size_t bytes = size_t(m) * n * 4 + q.size() + n * HM_KEY_BYTES + 4 * (table.size() + m * 33);
    if (variants) {
        check(single());
        return index_variants(b, p, scores, reference, len, blocks, ids, bytes);
    }
    b.run("index_l20_single_rows", m, n, 128, bytes, 0, single, [&](Errors &) {
        auto got = reference.read();
        for (unsigned r = 0; r < m; ++r)
            for (unsigned i = 0; i < n; ++i) {
                float v = got[size_t(r) * n + i];
                if (i < lengths[r] ? !std::isfinite(v) : v != -INFINITY) fail("causal index score");
            }
    });
    size_t size = hm_select_scratch_bytes(m, n, 0);
    Buffer<unsigned> scratch(size / 4);
    auto select = [&](const float *x) {
        check(hm_select_tiled(b.ctx, {x, len.p, nullptr, ids.p, nullptr, blocks.p,
                                      m, n, scratch.p, size}));
        if (b.error.read()[0]) fail("index selection rejected");
    };
    select(reference.p);
    auto tokens = ids.read();
    auto kept = blocks.read();
    b.run(m == 64 ? "index_l20_m64" : mixed ? "index_l20_mixed" : "index_l20_m16", m, n, 128,
          bytes, 0, [&] { return hm_index_iu8(b.ctx, p); }, [&](Errors &e) {
              if (std::memcmp(scores.read().data(), reference.read().data(), scores.size * 4))
                  fail("tiled index score mismatch");
              select(scores.p);
              e.exact(ids.read(), tokens);
              e.exact(blocks.read(), kept);
          });
}

void flat_index_check(Bench &b) {
    constexpr unsigned m = 17, n = 67;
    vector<uint8_t> q(m * 32 * HM_KEY_BYTES), k(n * HM_KEY_BYTES);
    vector<unsigned> lengths(m);
    vector<float> weights(m * 32), expected(m * n, -INFINITY);
    for (auto *v : {&q, &k})
        for (unsigned i = 0; i < v->size(); ++i)
            (*v)[i] = i % HM_KEY_BYTES < 64 ? rng() : 124 + rng() % 2;
    for (auto &w : weights) w = (int(rng() % 3) - 1) / 32.f;
    // The last scale is unreachable for every row until the second launch.
    k.back() = 255;
    for (unsigned r = 0; r < m; ++r) {
        lengths[r] = r % 3 == 0 ? 0 : n - r;
        for (unsigned i = 0; i < lengths[r]; ++i)
            expected[r * n + i] = ref::index(&q[r * 32 * HM_KEY_BYTES], &k[i * HM_KEY_BYTES],
                                              &weights[r * 32]);
    }
    Buffer<uint8_t> dq(q), dk(k);
    Buffer<unsigned> len(lengths);
    Buffer<float> dw(weights), out(expected.size());
    hm_index p{dq.p, dk.p, dw.p, len.p, nullptr, out.p, m, n, {}, nullptr};
    check(hm_index_iu8(b.ctx, p));
    if (out.read() != expected || b.error.read()[0]) fail("tiled flat scores or causal mask");
    lengths[0] = n;
    Buffer<unsigned> reachable(lengths);
    p.lengths = reachable.p;
    check(hm_index_iu8(b.ctx, p));
    if (b.error.read()[0] != HM_NONFINITE) fail("tiled index accepted a reachable invalid scale");
    check(hipMemsetAsync(b.error.p, 0, sizeof(unsigned)));
}
