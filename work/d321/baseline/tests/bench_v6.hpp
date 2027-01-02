// Runs on the target using the benchmark's stream, event timing and error checks.
__global__ void check_fp8_pairs(unsigned *error) {
    if (!v6::fp8_matches(blockIdx.x * blockDim.x + threadIdx.x)) atomicOr(error, 1u);
}

void check_dense_gemv(Bench &b, const hm_bf16 *x, const hm_bf16 *w, unsigned k,
                      const vector<float> &expected) {
    unsigned n = expected.size();
    vector<hm_bf16> rounded(n);
    std::transform(expected.begin(), expected.end(), rounded.begin(), ref::bf);
    Buffer<float> y(n);
    Buffer<hm_bf16> z(n);
    b.run("bf16_gemv", 1, n, k, 2 * (k + n * k) + 4 * n, 2ull * n * k,
          [&] { return hm_bf16_gemv(b.ctx, x, w, y.p, n, k); },
          [&](Errors &e) { e.exact(y.read(), expected); });
    b.run("direct_bf16", 1, n, k, 2 * (k + n * k + n), 2ull * n * k,
          [&] { return hm_bf16_gemv_bf16(b.ctx, x, w, z.p, n, k); },
          [&](Errors &e) { e.exact(z.read(), rounded); });
}

void small_dense(Bench &b) {
    constexpr unsigned k = 5120;
    // One extra row keeps this reference on the four-wave path.
    Buffer<hm_bf16> x(inputs(k)), w(inputs(513 * k));
    Buffer<float> baseline(513);
    check(hm_bf16_gemv(b.ctx, x.p, w.p, baseline.p, 513, k));
    auto full = baseline.read();
    for (unsigned n : {384, 512})
        check_dense_gemv(b, x.p, w.p, k, vector<float>(full.begin(), full.begin() + n));
}

void cached_dense(Bench &b) {
    constexpr unsigned n = 43104, k = 256;
    auto x = inputs(k), w = inputs(n * k);
    for (auto *v : {&x, &w})
        for (auto &a : *v) a = ref::bf(std::round(ref::expand(a) * 32) / 32);
    Buffer<hm_bf16> dx(x), dw(w);
    check_dense_gemv(b, dx.p, dw.p, k, ref::dense(x, w, k));
}

void dense_rows_bench(Bench &b, unsigned n, unsigned k) {
    constexpr unsigned rows = 8;
    Buffer<hm_bf16> x(inputs(rows * k)), w(inputs(n * k));
    Buffer<float> baseline(rows * n);
    for (unsigned r = 0; r < rows; r++)
        check(hm_bf16_gemv(b.ctx, x.p + r * k, w.p, baseline.p + r * n, n, k));
    auto expected = baseline.read();
    for (unsigned m = rows; m >= 2; --m) {
        expected.resize(m * n);
        vector<hm_bf16> rounded(m * n);
        std::transform(expected.begin(), expected.end(), rounded.begin(), ref::bf);
        Buffer<float> y(m * n);
        Buffer<hm_bf16> z(m * n);
        size_t bytes = 2ull * (m + n) * k, flops = 2ull * m * n * k;
        b.run("bf16_gemm_rows", m, n, k, bytes + 4 * m * n, flops,
              [&] { return hm_bf16_gemm(b.ctx, x.p, w.p, y.p, m, n, k); },
              [&](Errors &e) { e.exact(y.read(), expected); });
        b.run("direct_bf16", m, n, k, bytes + 2 * m * n, flops,
              [&] { return hm_bf16_gemm_bf16(b.ctx, x.p, w.p, z.p, m, n, k); },
              [&](Errors &e) { e.exact(z.read(), rounded); });
    }
}

void fast_moe_bench(Bench &b, unsigned m, unsigned h, unsigned k = 5120) {
    v6::Moe f(m, h, k);
    vector<hm_expert> experts;
    std::array<std::optional<Buffer<uint8_t>>, 7 * 3 * 2> storage;
    size_t bytes = f.k * 6 + 6 * 8, i = 0;
    auto upload = [&](const v6::Matrix &w) {
        bytes += w.data.size() + w.scales.size();
        return hm_weights{storage[i++].emplace(w.data).p, storage[i++].emplace(w.scales).p};
    };
    for (auto &w : f.w) experts.push_back({upload(w[0]), upload(w[1]), upload(w[2])});
    Buffer<hm_expert> de(experts);
    Buffer<unsigned> ids(f.ids);
    Buffer<float> routes(f.routes), y(m * k);
    Buffer<hm_bf16> x(f.x);
    Buffer<uint8_t> scratch(m * ((k + 7 * h) / 32 * HM_GROUP_BYTES + 7 * sizeof(unsigned)));
    hm_moe p{x.p, de.p, ids.p, routes.p, scratch.p, y.p, m, k, h, 6, 1u << 26};
    size_t flops = 7ull * 6 * h * k * m;
    if (m == 1 && h == 768 && k == 5120)
        b.run("persistent_moe_strict", m, h, k, bytes, flops,
              [&] { return hm_moe_persistent(b.ctx, p, 160); },
              [&](Errors &e) { e.exact(y.read(), f.expected); });
    // A missing fast-path write must not inherit a correct strict result.
    check(hipMemset(scratch.p, 0xff, scratch.size));
    check(hipMemset(y.p, 0xff, y.size * sizeof(float)));
    b.run(
        "persistent_moe_fast", m, h, k, bytes * m, flops,
        [&] { return hm_moe_persistent_fast(b.ctx, p, 160); },
        [&](Errors &e) { f.verify(e, y.read()); });

    auto first = y.read();
    if (m >= 2 && m <= 8) {
        check(hipMemset(y.p, 0xff, y.size * sizeof(float)));
        for (unsigned r = 0; r < m; r++) {
            auto row = p;
            row.m = 1;
            row.x += r * k;
            row.ids += r * 6;
            row.routes += r * 6;
            row.y += r * k;
            check(hm_moe_persistent_fast(b.ctx, row, 160));
        }
        Errors{}.exact(y.read(), first);
        if (b.error.read()[0]) fail("single-row fast MoE rejected");
    }
    for (unsigned r = 0; r < m; r++) {
        auto id = f.ids.begin() + 6 * r;
        auto weight = f.routes.begin() + 6 * r;
        std::reverse(id, id + 6);
        std::reverse(weight, weight + 6);
    }
    Buffer<unsigned> reversed(f.ids);
    Buffer<float> weights(f.routes);
    p.ids = reversed.p;
    p.routes = weights.p;
    check(hipMemset(y.p, 0xff, y.size * sizeof(float)));
    check(hm_moe_persistent_fast(b.ctx, p, 160));
    Errors{}.exact(y.read(), first);
    if (b.error.read()[0]) fail("permuted routes rejected");
    auto expect_error = [&](hm_status_t code, const char *message) {
        check(hm_moe_persistent_fast(b.ctx, p, 160));
        if (b.error.read()[0] != unsigned(code)) fail(message);
        check(hipMemset(b.error.p, 0, sizeof(unsigned)));
    };
    for (unsigned id : {6u, f.ids[f.ids.size() - 2]}) {
        f.ids.back() = id;
        Buffer<unsigned> invalid(f.ids);
        p.ids = invalid.p;
        expect_error(HM_INVALID_ARGUMENT, "invalid fast MoE IDs accepted");
    }
    p.ids = reversed.p;
    f.routes.back() = INFINITY;
    Buffer<float> infinite(f.routes);
    p.routes = infinite.p;
    expect_error(HM_NONFINITE, "infinite route accepted");
    p.routes = weights.p;
    f.x.back() = 0x7fc0;
    Buffer<hm_bf16> invalid_x(f.x);
    p.x = invalid_x.p;
    expect_error(HM_NONFINITE, "NaN activation accepted");
    p.x = x.p;
    for (unsigned i = 0; i < 3; i++) {
        auto data = f.w[6][i].data;
        data.back() = 0x7f;
        Buffer<uint8_t> nan(data);
        auto bad = experts;
        auto &shared = bad.back();
        (i == 0 ? shared.w1 : i == 1 ? shared.w3 : shared.w2).data = nan.p;
        Buffer<hm_expert> invalid(bad);
        p.expert = invalid.p;
        expect_error(HM_NONFINITE, "lost shared FP8 NaN");
    }
}

void direct_bf16(Bench &b, unsigned m, unsigned n, unsigned k, unsigned offset = 0) {
    Buffer<hm_bf16> x(inputs(m * k + offset)), w(inputs(n * k + offset)), y(m * n);
    Buffer<float> prior(m * n);
    auto a = x.p + offset, weights = w.p + offset;
    check(m == 1 ? hm_bf16_gemv(b.ctx, a, weights, prior.p, n, k)
                 : hm_bf16_gemm(b.ctx, a, weights, prior.p, m, n, k));
    auto fp32 = prior.read();
    vector<hm_bf16> want(fp32.size());
    std::transform(fp32.begin(), fp32.end(), want.begin(), ref::bf);
    b.run(
        "direct_bf16", m, n, k, 2 * (m * k + n * k + m * n), 2ull * m * n * k,
        [&] {
            return m == 1 ? hm_bf16_gemv_bf16(b.ctx, a, weights, y.p, n, k)
                          : hm_bf16_gemm_bf16(b.ctx, a, weights, y.p, m, n, k);
        },
        [&](Errors &e) { e.exact(y.read(), want); });
}

void grouped_fp8(Bench &b, unsigned groups, unsigned n, unsigned k) {
    Matrix w(groups * n, k, true);
    unsigned stride = ((n + 31) / 32) * (k / 32);
    w.scales.resize(groups * stride, 119);
    Buffer<uint8_t> data(w.data), scales(w.scales);
    Buffer<hm_bf16> x(inputs(groups * k)), y(groups * n), prior(groups * n);
    for (unsigned g = 0; g < groups; g++)
        check(hm_fp8_ue8m0_gemv_bf16(b.ctx, x.p + g * k, {data.p + g * n * k, scales.p + g * stride},
                                     prior.p + g * n, HM_BF16, n, k));
    b.run(
        "grouped_fp8", groups, n, k, 2 * (x.size + y.size) + w.bytes(), 2ull * groups * n * k,
        [&] {
            return hm_fp8_ue8m0_grouped_gemv_bf16(b.ctx, x.p, {data.p, scales.p}, y.p, groups, n, k);
        },
        [&](Errors &e) { e.exact(y.read(), prior.read()); });
}
