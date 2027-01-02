// Time the full matrix and compare a deterministic cross-section to FP32.
// Check every cell for the small, ragged case.
void prefill_bench(Bench &b, unsigned m, unsigned n, unsigned k) {
    auto x = inputs(m * k), w = inputs(n * k);
    for (auto *v : {&x, &w})
        for (auto &a : *v) a = ref::bf(std::round(ref::expand(a) * 32) / 32);
    Buffer<hm_bf16> dx(x), dw(w), out(m * n);
    Buffer<float> y(m * n);
    size_t bytes = 2 * (x.size() + w.size()), work = 2ull * m * n * k;
    vector<float> fp32;
    b.run(
        "prefill", m, n, k, bytes + 4 * y.size, work,
        [&] { return hm_bf16_gemm(b.ctx, dx.p, dw.p, y.p, m, n, k); },
        [&](Errors &e) {
            fp32 = y.read();
            for (unsigned r = 0; r < m; ++r)
                for (unsigned c = 0; c < n; ++c) {
                    float got = fp32[r * n + c];
                    if (!std::isfinite(got)) fail("nonfinite prefill");
                    if (k >= 1280 && r && r + 1 != m && c != (r * 113) % n) continue;
                    float sum = 0;
                    for (unsigned i = 0; i < k; ++i)
                        sum = std::fma(ref::expand(x[r * k + i]), ref::expand(w[c * k + i]), sum);
                    e.compare(got, sum, 2.e-5f);
                }
        });
    b.run(
        "prefill_bf16", m, n, k, bytes + 2 * out.size, work,
        [&] { return hm_bf16_gemm_bf16(b.ctx, dx.p, dw.p, out.p, m, n, k); },
        [&](Errors &e) {
            auto got = out.read();
            for (unsigned i = 0; i < got.size(); ++i)
                e.compare(ref::expand(got[i]), ref::expand(ref::bf(fp32[i])));
        });
    if (k == 80) {
        x.back() = 0x7fc0;
        Buffer<hm_bf16> nan(x);
        check(hm_bf16_gemm(b.ctx, nan.p, dw.p, y.p, m, n, k));
        if (b.error.read()[0] != HM_NONFINITE) fail("accepted prefill NaN tail");
        check(hipMemsetAsync(b.error.p, 0, sizeof(unsigned)));
        w.back() = 0x7f80;
        Buffer<hm_bf16> inf(w);
        check(hm_bf16_gemm_bf16(b.ctx, dx.p, inf.p, out.p, m, n, k));
        if (b.error.read()[0] != HM_NONFINITE) fail("accepted prefill infinite weight");
        check(hipMemsetAsync(b.error.p, 0, sizeof(unsigned)));
    }
}

void grouped_tails(Bench &, hm_moe_grouped, const vector<hm_expert> &, Buffer<float> &);

void grouped_errors(Bench &b, unsigned m = 35) {
    v6::Moe f(m, 64, 96);
    v9::Routes csr(f.ids, 6);
    vector<hm_expert> experts;
    std::array<std::optional<Buffer<uint8_t>>, 42> storage;
    unsigned i = 0;
    auto upload = [&](const v6::Matrix &w) {
        return hm_weights{storage[i++].emplace(w.data).p, storage[i++].emplace(w.scales).p};
    };
    for (auto &w : f.w) experts.push_back({upload(w[0]), upload(w[1]), upload(w[2])});
    Buffer<hm_expert> de(experts);
    Buffer<unsigned> offsets(csr.offsets), jobs(csr.jobs);
    Buffer<hm_bf16> x(f.x);
    Buffer<float> routes(f.routes), y(f.m * f.k);
    Buffer<uint8_t> scratch(hm_moe_grouped_scratch_bytes(f.m, f.k, f.h, 6));
    hm_moe_grouped p{x.p,          de.p, offsets.p, jobs.p, routes.p, scratch.p,
                     scratch.size, y.p,  f.m,       f.k,    f.h,      6};
    check(hm_moe_grouped_prefill(b.ctx, p));
    auto first = y.read();
    Errors e;
    e.name = "grouped oracle";
    f.verify(e, first);
    if (b.error.read()[0]) fail("valid grouped request rejected");
    y.poison();
    scratch.poison();
    check(hm::bench::grouped(b.ctx, p, hm::bench::Panel::a36, hm::bench::Panel::a36));
    e.name = "a36 oracle";
    e.exact(y.read(), first);
    if (b.error.read()[0]) fail("valid a36 request rejected");
    if (m == v9::tail_rows) grouped_tails(b, p, experts, y);
    v9::reverse(f.ids, f.routes);
    v9::Routes reversed(f.ids, 6);
    Buffer<unsigned> permuted(reversed.jobs);
    Buffer<float> weights(f.routes);
    p.jobs = permuted.p;
    p.routes = weights.p;
    check(hipMemsetAsync(y.p, 0xff, y.size * sizeof(float)));
    check(hm_moe_grouped_prefill(b.ctx, p));
    e.name = "grouped route reversal";
    e.exact(y.read(), first);
    if (b.error.read()[0]) fail("permuted grouped request rejected");
    auto expect = [&](hm_moe_grouped bad, hm_status_t code) {
        check(hm_moe_grouped_prefill(b.ctx, bad));
        if (b.error.read()[0] != unsigned(code)) fail("wrong grouped error status");
        check(hipMemsetAsync(b.error.p, 0, sizeof(unsigned)));
    };
    auto a = p;
    csr.offsets[1] = UINT32_MAX;
    Buffer<unsigned> invalid_offsets(csr.offsets);
    a.offsets = invalid_offsets.p;
    expect(a, HM_INVALID_ARGUMENT);
    for (unsigned value : {csr.jobs.front(), 6 * f.m}) {
        a = p;
        csr.jobs.back() = value;
        Buffer<unsigned> invalid_jobs(csr.jobs);
        a.jobs = invalid_jobs.p;
        expect(a, HM_INVALID_ARGUMENT);
    }
    a = p;
    f.routes.back() = NAN;
    Buffer<float> invalid_routes(f.routes);
    a.routes = invalid_routes.p;
    expect(a, HM_NONFINITE);
    a = p;
    f.x.back() = 0x7fc0;
    Buffer<hm_bf16> invalid_x(f.x);
    a.x = invalid_x.p;
    expect(a, HM_NONFINITE);
    a = p;
    auto bad = experts;
    bad[0].w2.data++;
    Buffer<hm_expert> misaligned(bad);
    a.expert = misaligned.p;
    expect(a, HM_INVALID_ARGUMENT);
    for (unsigned id : {0, 6}) {
        bad = experts;
        auto scales = f.w[id][1].scales;
        scales.back() = 255;
        Buffer<uint8_t> invalid(scales);
        bad[id].w3.scales = invalid.p;
        Buffer<hm_expert> invalid_experts(bad);
        a.expert = invalid_experts.p;
        expect(a, HM_NONFINITE);
    }
    bad = experts;
    f.w[6][2].data.back() = 0x7f;
    Buffer<uint8_t> nan(f.w[6][2].data);
    bad[6].w2.data = nan.p;
    Buffer<hm_expert> invalid_fp8(bad);
    a.expert = invalid_fp8.p;
    expect(a, HM_NONFINITE);
    auto expect_a36 = [&](hm_moe_grouped bad, hm_status_t code) {
        check(hm::bench::grouped(b.ctx, bad, hm::bench::Panel::a36, hm::bench::Panel::a36));
        if (b.error.read()[0] != unsigned(code)) fail("wrong a36 error status");
        check(hipMemsetAsync(b.error.p, 0, sizeof(unsigned)));
    };
    a = p;
    a.offsets = invalid_offsets.p;
    expect_a36(a, HM_INVALID_ARGUMENT);
    csr.jobs.back() = 6 * f.m;
    Buffer<unsigned> invalid_jobs_a36(csr.jobs);
    a = p;
    a.jobs = invalid_jobs_a36.p;
    expect_a36(a, HM_INVALID_ARGUMENT);
    a = p;
    a.routes = invalid_routes.p;
    expect_a36(a, HM_NONFINITE);
    a = p;
    a.x = invalid_x.p;
    expect_a36(a, HM_NONFINITE);
    a = p;
    a.expert = misaligned.p;
    expect_a36(a, HM_INVALID_ARGUMENT);
    bad = experts;
    auto scales_a36 = f.w[0][1].scales;
    scales_a36.back() = 255;
    Buffer<uint8_t> invalid_scales_a36(scales_a36);
    bad[0].w3.scales = invalid_scales_a36.p;
    Buffer<hm_expert> invalid_experts_a36(bad);
    a = p;
    a.expert = invalid_experts_a36.p;
    expect_a36(a, HM_NONFINITE);
    bad = experts;
    f.w[6][2].data.back() = 0x7f;
    Buffer<uint8_t> nan_a36(f.w[6][2].data);
    bad[6].w2.data = nan_a36.p;
    Buffer<hm_expert> invalid_fp8_a36(bad);
    a = p;
    a.expert = invalid_fp8_a36.p;
    expect_a36(a, HM_NONFINITE);
    // Mixed a36/padded requests must be rejected before launch.
    if (hm::bench::grouped(b.ctx, p, hm::bench::Panel::a36, hm::bench::Panel::padded) !=
        HM_INVALID_ARGUMENT)
        fail("mixed a36 panel accepted");
    if (b.error.read()[0]) fail("mixed a36 panel launched");
}

void grouped_variants(Bench &, hm_moe_grouped, Buffer<float> &, size_t, size_t, size_t,
                      const v9::RouteTrace *);
void time_expert_scales(Bench &, hm_moe_grouped, Buffer<float> &, const vector<unsigned> &,
                        const vector<hm_expert> &, const vector<std::array<v6::Matrix, 3>> &, size_t);

enum class GroupBench { standard, panels, scales };
void grouped_bench(Bench &b, std::initializer_list<unsigned> batches,
                   GroupBench mode = GroupBench::standard, const v9::RouteTrace *trace = nullptr) {
    constexpr unsigned h = 768, k = 5120, count = 384;
    // Distinct storage and random weights per expert. Retain the host
    // matrices to check complete first and last rows outside the event.
    vector<std::array<v6::Matrix, 3>> matrices(count + 1);
    vector<hm_expert> experts;
    std::array<std::optional<Buffer<uint8_t>>, (count + 1) * 6> storage;
    size_t bytes = 0, index = 0;
    for (unsigned id = 0; id <= count; ++id) {
        bool shared = id == count;
        auto upload = [&](v6::Matrix &w) {
            w.data.resize(h * k / (shared ? 1 : 2));
            w.scales.resize(h * k / (shared ? 1024 : 32));
            for (auto &v : w.data) {
                v = rng();
                if (shared && (v & 127) == 127) v ^= 1;
            }
            for (auto &s : w.scales) s = (shared ? 113 : 118) + rng() % 3;
            bytes += w.data.size() + w.scales.size();
            return hm_weights{storage[index++].emplace(w.data).p,
                              storage[index++].emplace(w.scales).p};
        };
        auto &w = matrices[id];
        experts.push_back({upload(w[0]), upload(w[1]), upload(w[2])});
    }
    Buffer<hm_expert> de(experts);
    for (unsigned m : batches) {
        auto x = inputs(m * k);
        vector<unsigned> ids(m * 6);
        vector<float> routes(m * 6);
        for (unsigned j = 0; j < ids.size(); ++j) {
            ids[j] = (j * 53) % count;
            routes[j] = (1 + rng() % 128) / 512.f;
        }
        v9::Routes csr(ids, count);
        size_t active_bytes = bytes;
        for (unsigned e = 0; e < count; ++e)
            if (csr.offsets[e] == csr.offsets[e + 1])
                for (const auto &w : matrices[e]) active_bytes -= w.data.size() + w.scales.size();
        Buffer<unsigned> offsets(csr.offsets), jobs(csr.jobs);
        Buffer<float> dr(routes), y(m * k);
        Buffer<hm_bf16> dx(x);
        Buffer<uint8_t> scratch(hm_moe_grouped_scratch_bytes(m, k, h, count));
        hm_moe_grouped p{dx.p,         de.p, offsets.p, jobs.p, dr.p, scratch.p,
                         scratch.size, y.p,  m,         k,      h,    count};
        if (mode == GroupBench::scales) {
            time_expert_scales(b, p, y, ids, experts, matrices, active_bytes);
            continue;
        }
        if (mode == GroupBench::panels) {
            size_t common = 6 * x.size() + 8 * ids.size() + 4 * offsets.size;
            size_t expert = 3 * (h * k / 2 + h * k / 32);
            grouped_variants(b, p, y, common + active_bytes, common + bytes, expert, trace);
            continue;
        }
        b.run(
            "grouped_moe", m, h, k, active_bytes + 6 * x.size() + 8 * ids.size() + 4 * offsets.size,
            42ull * m * h * k, [&] { return hm_moe_grouped_prefill(b.ctx, p); },
            [&](Errors &e) {
                auto got = y.read();
                for (float v : got)
                    if (!std::isfinite(v)) fail("nonfinite grouped output");
                for (unsigned r : {0u, m - 1}) {
                    vector<hm_bf16> row(x.begin() + r * k, x.begin() + (r + 1) * k);
                    vector<float> want(k), bound(k);
                    auto first = ids.begin() + r * 6;
                    for (unsigned id = 0; id <= count; ++id) {
                        auto it = std::find(first, first + 6, id);
                        if (id != count && it == first + 6) continue;
                        auto &w = matrices[id];
                        auto previous = want;
                        ref::expert(row, w[0], w[1], w[2], h, id == count,
                                    id == count ? 1.f : routes[it - ids.begin()], want);
                        for (unsigned j = 0; j < k; ++j)
                            bound[j] += v6::Moe::bf16_ulp(want[j] - previous[j]);
                    }
                    for (unsigned j = 0; j < k; ++j)
                        e.compare(got[r * k + j], want[j], std::min(1.e-3f, bound[j]));
                }
            });
    }
}
