// Reuse the benchmark's cold sweep, timing events and device-error checks.
// Device-to-device comparisons below also check the sign of zero.
template <class T>
void exact_bits(Errors &e, const vector<T> &got, const vector<T> &want) {
    e.exact(got, want);
    if (std::memcmp(got.data(), want.data(), got.size() * sizeof(T))) fail("bit pattern mismatch");
}

void device_error(Bench &b, hm_status_t expected) {
    if (b.error.read()[0] != unsigned(expected)) fail("unexpected device error");
    check(hipMemsetAsync(b.error.p, 0, sizeof(unsigned)));
}

void dedup_variants(Bench &, hm_moe_dedup, const vector<unsigned> &, Buffer<float> &,
                    const vector<float> &, size_t);
void fp8_variants(Bench &, const hm_bf16 *, hm_weights, Buffer<hm_bf16> &, const vector<hm_bf16> &,
                  unsigned, unsigned, unsigned, unsigned, size_t);

void dedup_bench(Bench &b, unsigned m, unsigned unique = 0, bool variants = false) {
    constexpr unsigned k = 5120, h = 768, experts = 384;
    vector<unsigned> ids(m * 6);
    if (unique) {
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = unique - 1 - i % unique;
    } else {
        vector<unsigned> pool(experts);
        std::iota(pool.begin(), pool.end(), 0);
        for (unsigned r = 0; r < m; ++r) {
            std::shuffle(pool.begin(), pool.end(), rng);
            std::copy_n(pool.begin(), 6, ids.begin() + r * 6);
        }
    }
    auto active = ids;
    std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    active.push_back(experts);
    vector<hm_expert> weights(experts + 1);
    vector<std::optional<Buffer<uint8_t>>> storage(6 * active.size());
    size_t bytes = 0, cursor = 0;
    for (unsigned id : active) {
        bool shared = id == experts;
        auto upload = [&](unsigned n, unsigned width) {
            Matrix w(n, width, shared);
            bytes += w.bytes();
            return hm_weights{storage[cursor++].emplace(w.data).p,
                              storage[cursor++].emplace(w.scales).p};
        };
        weights[id] = {upload(h, k), upload(h, k), upload(k, h)};
    }
    vector<float> routes(m * 6);
    for (auto &route : routes) route = (1 + rng() % 128) / 512.f;
    Buffer<hm_bf16> x(inputs(m * k));
    Buffer<hm_expert> de(weights);
    Buffer<unsigned> di(ids);
    Buffer<float> dr(routes), y(m * k), baseline(m * k);
    Buffer<uint8_t> scratch(hm_moe_decode_dedup_scratch_bytes(m, k, h, experts, 6));
    Buffer<uint8_t> groups(m * ((k + 7 * h) / 32 * HM_GROUP_BYTES + 7 * sizeof(unsigned)));
    hm_moe old{x.p, de.p, di.p, dr.p, groups.p, baseline.p, m, k, h, experts, 1u << 26};
    hm_moe_dedup p{x.p, de.p, nullptr, nullptr, nullptr, di.p, dr.p, scratch.p,
                   scratch.size, y.p, m, k, h, experts, 6};
    // The independent reference accepts at most sixteen rows per launch.
    for (unsigned r = 0; r < m; r += 16) {
        old.m = std::min(16u, m - r);
        old.x = x.p + r * k;
        old.ids = di.p + r * 6;
        old.routes = dr.p + r * 6;
        old.y = baseline.p + r * k;
        check(hm_moe_persistent_fast(b.ctx, old, 160));
    }
    auto want = baseline.read();
    if (b.error.read()[0]) fail("MoE reference rejected");
    if (variants)
        return dedup_variants(b, p, ids, y, want, bytes + 6 * x.size + 8 * ids.size());
    b.run("dedup_moe", m, h, k, bytes + 6 * x.size + 8 * ids.size(), 42ull * m * h * k,
          [&] { return hm_moe_decode_dedup(b.ctx, p); },
          [&](Errors &e) { exact_bits(e, y.read(), want); });
    for (unsigned bad : {experts, ids[ids.size() - 2]}) {
        ids.back() = bad;
        Buffer<unsigned> invalid(ids);
        p.ids = invalid.p;
        check(hm_moe_decode_dedup(b.ctx, p));
        device_error(b, HM_INVALID_ARGUMENT);
    }
    p.ids = di.p;
    routes.back() = INFINITY;
    Buffer<float> invalid(routes);
    p.routes = invalid.p;
    check(hm_moe_decode_dedup(b.ctx, p));
    device_error(b, HM_NONFINITE);
}

void native_shared_bench(Bench &b, unsigned m = 16) {
    constexpr unsigned k = 64, h = 96, experts = 6;
    v6::Moe f(m, h, k);
    vector<unsigned> ids(m * 3);
    vector<float> routes(m * 3);
    for (unsigned i = 0; i < m * 3; ++i) {
        ids[i] = (i % 3 + i / 3) % experts;
        routes[i] = f.routes[i];
    }
    vector<hm_expert> weights;
    std::array<std::optional<Buffer<uint8_t>>, 6 * experts> storage;
    size_t bytes = 6 * m * k + 8 * ids.size() + 6 * h * k, cursor = 0;
    auto upload = [&](v6::Matrix &w) {
        bytes += w.data.size() + w.scales.size();
        return hm_weights{storage[cursor++].emplace(w.data).p, storage[cursor++].emplace(w.scales).p};
    };
    for (unsigned i = 0; i < experts; ++i) {
        auto &w = f.w[i];
        weights.push_back({upload(w[0]), upload(w[1]), upload(w[2])});
    }
    auto gate = inputs(h * k), up = inputs(h * k), down = inputs(k * h);
    for (auto *v : {&gate, &up, &down, &f.x})
        for (auto &a : *v) a = ref::bf(std::round(ref::expand(a) * 8) / 4.f);
    vector<float> want, bound;
    for (unsigned r = 0; r < m; ++r) {
        vector<hm_bf16> x(f.x.begin() + r * k, f.x.begin() + (r + 1) * k);
        vector<float> out(k), row_bound(k);
        for (unsigned i = 0; i < experts; ++i)
            for (unsigned j = r * 3; j < (r + 1) * 3; ++j)
                if (ids[j] == i) {
                    vector<float> prev = out;
                    ref::expert(x, f.w[i][0], f.w[i][1], f.w[i][2], h, false, routes[j], out);
                    for (unsigned c = 0; c < k; ++c)
                        row_bound[c] += v6::Moe::bf16_ulp(out[c] - prev[c]);
                }
        auto g = ref::dense(x, gate, k), u = ref::dense(x, up, k);
        vector<hm_bf16> mid(h);
        for (unsigned i = 0; i < h; ++i)
            mid[i] = ref::bf(ref::swiglu(ref::expand(ref::bf(g[i])), ref::expand(ref::bf(u[i]))));
        auto result = ref::dense(mid, down, h);
        for (unsigned i = 0; i < k; ++i) {
            float sh = ref::expand(ref::bf(result[i]));
            float wv = out[i] + sh;
            float lo = (out[i] - row_bound[i]) + sh;
            float hi = (out[i] + row_bound[i]) + sh;
            float base = std::max(wv - lo, hi - wv);
            // Allow 1 extra FP32 ULP on the final routed+shared sum when a routed fdot2 tie flips.
            float ulp = std::abs(std::nextafter(wv, wv >= 0.f ? INFINITY : -INFINITY) - wv);
            want.push_back(wv);
            bound.push_back(std::min(1.e-3f, base + 8.f * ulp));
        }
    }
    Buffer<hm_bf16> x(f.x), w1(gate), w3(up), w2(down);
    Buffer<hm_expert> de(weights);
    Buffer<unsigned> di(ids);
    Buffer<float> dr(routes), y(m * k);
    Buffer<uint8_t> scratch(hm_moe_decode_dedup_scratch_bytes(m, k, h, experts, 3));
    hm_moe_dedup p{x.p, de.p, w1.p, w3.p, w2.p, di.p, dr.p, scratch.p,
                   scratch.size, y.p, m, k, h, experts, 3};
    b.run("dedup_moe_bf16_shared", m, h, k, bytes, 24ull * m * h * k,
          [&] { return hm_moe_decode_dedup(b.ctx, p); },
          [&](Errors &e) {
              auto got = y.read();
              if (got.size() != want.size()) fail("wrong dedup BF16 shared output size");
              for (size_t i = 0; i < got.size(); ++i) e.compare(got[i], want[i], bound[i]);
          });
    // Zero routed weights isolate the native BF16 shared expert for bit-exact verification.
    vector<float> zero_routes(m * 3, 0.f);
    Buffer<float> dz(zero_routes);
    auto p_shared = p;
    p_shared.routes = dz.p;
    check(hm_moe_decode_dedup(b.ctx, p_shared));
    vector<float> shared_want;
    for (unsigned r = 0; r < m; ++r) {
        vector<hm_bf16> xrow(f.x.begin() + r * k, f.x.begin() + (r + 1) * k);
        auto g = ref::dense(xrow, gate, k), u = ref::dense(xrow, up, k);
        vector<hm_bf16> mid(h);
        for (unsigned i = 0; i < h; ++i)
            mid[i] = ref::bf(ref::swiglu(ref::expand(ref::bf(g[i])), ref::expand(ref::bf(u[i]))));
        auto result = ref::dense(mid, down, h);
        for (unsigned i = 0; i < k; ++i) shared_want.push_back(ref::expand(ref::bf(result[i])));
    }
    Errors shared_err;
    exact_bits(shared_err, y.read(), shared_want);
    if (b.error.read()[0]) fail("dedup BF16 shared-only rejected");
}

void strided_fp8_bench(Bench &b, unsigned m, unsigned groups, unsigned n, unsigned k,
                       bool variants = false) {
    const unsigned scales = ((n + 31) / 32) * (k / 32);
    auto x = inputs(m * groups * k);
    vector<uint8_t> data, codes;
    for (unsigned g = 0; g < groups; ++g) {
        Matrix w(n, k, true);
        data.insert(data.end(), w.data.begin(), w.data.end());
        codes.insert(codes.end(), w.scales.begin(), w.scales.end());
    }
    Buffer<hm_bf16> dx(x), y(m * groups * n);
    Buffer<uint8_t> dw(data), ds(codes);
    hm_weights w{dw.p, ds.p};
    vector<hm_bf16> want(y.size);
    for (unsigned g = 0; g < groups; ++g) {
        vector<hm_bf16> a(m * k);
        for (unsigned r = 0; r < m; ++r)
            std::copy_n(x.begin() + (r * groups + g) * k, k, a.begin() + r * k);
        Buffer<hm_bf16> packed(a), out(m * n);
        hm_weights group{dw.p + g * n * k, ds.p + g * scales};
        if (m <= 16) {
            for (unsigned r = 0; r < m; ++r)
                check(hm_fp8_ue8m0_gemv_bf16(b.ctx, packed.p + r * k, group, out.p + r * n,
                                              HM_BF16, n, k));
        } else
            check(hm_fp8_ue8m0_gemm_wmma_bf16(b.ctx, packed.p, group, out.p, HM_BF16, m, n, k));
        auto result = out.read();
        for (unsigned r = 0; r < m; ++r)
            std::copy_n(result.begin() + r * n, n, want.begin() + (r * groups + g) * n);
    }
    if (b.error.read()[0]) fail("strided FP8 reference rejected");
    if (variants)
        return fp8_variants(b, dx.p, w, y, want, m, groups, n, k,
                            data.size() + codes.size() + 2 * (x.size() + y.size));
    b.run("grouped_fp8_gemm", m, n * groups, k, data.size() + codes.size() + 2 * (x.size() + y.size),
          2ull * m * n * k * groups,
          [&] { return hm_fp8_ue8m0_grouped_gemm_bf16(b.ctx, dx.p, w, y.p, m, groups, n, k); },
          [&](Errors &e) { exact_bits(e, y.read(), want); });
}

void zip_bench(Bench &b, unsigned m, unsigned n, unsigned k, bool check_schedule = false) {
    auto x = inputs(m * k), w = inputs(n * k);
    ref::Zip z(w);
    Buffer<hm_bf16> dx(x), dw(w), out(m * n);
    Buffer<float> raw(m * n), packed(m * n);
    Buffer<uint8_t> sm(z.sm), esc(z.escape);
    Buffer<unsigned> planes(z.planes), prefix(z.prefix);
    hm_zip3 zip{sm.p, planes.p, prefix.p, esc.p, 120};
    size_t work = 2ull * m * n * k;
    size_t bytes = 2 * x.size() + sm.size + esc.size + 4 * (planes.size + prefix.size);
    vector<float> want;
    b.run("zip3_raw_control", m, n, k, 2 * (x.size() + w.size()) + 4 * raw.size, work,
          [&] { return hm_bf16_gemm(b.ctx, dx.p, dw.p, raw.p, m, n, k); },
          [&](Errors &e) {
              want = raw.read();
              if (m > 16) {
                  for (float v : want)
                      if (!std::isfinite(v)) fail("nonfinite raw control");
                  return;
              }
              // Indexed GEMV always takes the original one-wave reduction.
              vector<unsigned> ids(n);
              std::iota(ids.begin(), ids.end(), 0);
              Buffer<unsigned> di(ids);
              Buffer<float> reference(m * n);
              for (unsigned r = 0; r < m; ++r)
                  check(hm_bf16_gemv_indexed(b.ctx, dx.p + r * k, dw.p, di.p, reference.p + r * n,
                                             n, n, k));
              exact_bits(e, want, reference.read());
          });
    b.run("zip3_gemm", m, n, k, bytes + 4 * raw.size, work,
          [&] { return hm_zip3_gemm(b.ctx, dx.p, zip, packed.p, m, n, k); },
          [&](Errors &e) { exact_bits(e, packed.read(), want); });
    vector<hm_bf16> rounded(want.size());
    std::transform(want.begin(), want.end(), rounded.begin(), ref::bf);
    b.run("zip3_gemm_bf16", m, n, k, bytes + 2 * out.size, work,
          [&] { return hm_zip3_gemm_bf16(b.ctx, dx.p, zip, out.p, m, n, k); },
          [&](Errors &e) { exact_bits(e, out.read(), rounded); });
    if (check_schedule) {
        raw.poison();
        check(hm::bench::fixed_prefill(b.ctx, dx.p, dw.p, raw.p, m, n, k));
        Errors e;
        e.name = "persistent vs fixed prefill";
        exact_bits(e, raw.read(), want);
        if (b.error.read()[0]) fail("fixed prefill control rejected");
    }
    if (m != 1) return;
    Buffer<hm_bf16> single(n);
    b.run("zip3_gemv_bf16", m, n, k, bytes + 2 * n, work,
          [&] { return hm_zip3_gemv_bf16(b.ctx, dx.p, zip, single.p, n, k); },
          [&](Errors &e) { exact_bits(e, single.read(), rounded); });
    if (k != 2048) return;
    constexpr unsigned count = 128;
    vector<unsigned> ids(count);
    vector<float> selected(count);
    for (unsigned i = 0; i < count; ++i) {
        ids[i] = rng() % n;
        selected[i] = want[ids[i]];
    }
    for (bool compressed : {false, true}) {
        Buffer<unsigned> di(ids);
        Buffer<float> y(count);
        auto run = [&](const unsigned *rows) {
            return compressed ? hm_zip3_gemv_indexed(b.ctx, dx.p, zip, rows, y.p, count, n, k)
                              : hm_bf16_gemv_indexed(b.ctx, dx.p, dw.p, rows, y.p, count, n, k);
        };
        size_t weights = compressed ? count * (k + k / 2) : count * k * 2;
        if (compressed)
            for (unsigned id : ids) {
                unsigned end = (id + 1) * (k / 32);
                weights += (end == z.prefix.size() ? z.escape.size() - 1 : z.prefix[end]) -
                           z.prefix[id * (k / 32)];
            }
        b.run(compressed ? "indexed_zip3" : "indexed_bf16", 1, count, k,
              weights + 2 * k + 8 * count, 2ull * count * k, [&] { return run(di.p); },
              [&](Errors &e) { exact_bits(e, y.read(), selected); });
        auto bad = ids;
        bad.back() = n;
        Buffer<unsigned> invalid(bad);
        check(run(invalid.p));
        device_error(b, HM_INVALID_ARGUMENT);
    }
}

void attention_parity(Bench &b, unsigned m = 64, unsigned n = 640) {
    constexpr unsigned heads = 24, width = 640;
    Buffer<hm_bf16> q(inputs(m * heads * 512)), kv(inputs(n * 512));
    vector<int> ids(m * width);
    vector<unsigned> pos(m);
    for (unsigned r = 0; r < m; ++r) {
        pos[r] = n - 1 + r;
        for (unsigned i = 0; i < width; ++i)
            ids[r * width + i] = n > width || (i + r) % 13 ? int(rng() % n) : -1;
    }
    Buffer<int> di(ids);
    Buffer<unsigned> dp(pos);
    Buffer<float> ds(random_floats(heads));
    Buffer<uint8_t> out(m * heads * HM_WINDOW_BYTES), baseline(out.size);
    hm_attention p{q.p, kv.p, di.p, dp.p, ds.p, nullptr, out.p, m, heads, n, width, 2, 0, {}, nullptr, 0};
    for (unsigned r = 0; r < m; ++r) {
        auto one = p;
        one.m = 1;
        one.q += r * heads * 512;
        one.indices += r * width;
        one.positions += r;
        one.output = baseline.p + r * heads * HM_WINDOW_BYTES;
        check(hm_sparse_mla(b.ctx, one));
    }
    if (n > width) {
        if (b.error.read()[0]) fail("shared KV reference rejected");
        b.run("sparse_mla_shared_24h_640", m, n, 512,
              2 * (q.size + kv.size) + out.size + 4 * (ids.size() + m + heads),
              4ull * m * heads * width * 512, [&] { return hm_sparse_mla(b.ctx, p); },
              [&](Errors &e) {
                  auto result = out.read(), reference = baseline.read();
                  auto diff = std::mismatch(result.begin(), result.end(), reference.begin());
                  if (diff.first != result.end()) {
                      size_t i = diff.first - result.begin();
                      std::fprintf(stderr, "attention m=%u n=%u row=%zu head=%zu byte=%zu\n",
                                   m, n, i / HM_WINDOW_BYTES / heads, i / HM_WINDOW_BYTES % heads,
                                   i % HM_WINDOW_BYTES);
                  }
                  exact_bits(e, result, reference);
              });
        return;
    }
    check(hm_sparse_mla(b.ctx, p));
    Errors e;
    exact_bits(e, out.read(), baseline.read());
    if (b.error.read()[0]) fail("attention parity rejected");
}

void bench_v10(Bench &b) {
    // Preserve the existing workload order and seeded inputs for A/B runs.
    for (unsigned m : {512, 2048})
        for (unsigned n : {1280, 5120, 12288})
            for (unsigned k : {1280, 5120}) prefill_bench(b, m, n, k);
    for (unsigned m : {1, 6, 16, 32, 64})
        for (unsigned width : {128, 640}) attention_bench(b, m, 24, width);
    grouped_errors(b);
    grouped_bench(b, {64, 512, 2048});
    dedup_bench(b, 6, 18);
    dedup_bench(b, 12, 26);
    native_shared_bench(b);
    for (unsigned m : {1, 6, 16, 64, 2048}) strided_fp8_bench(b, m, 3, 1024, 4096);
    strided_fp8_bench(b, 6, 2, 35, 96);
    strided_fp8_bench(b, 3, 2, 67, 768);
    strided_fp8_bench(b, 65, 2, 35, 96);
    for (unsigned m : {1, 6, 12, 16, 64, 2048}) zip_bench(b, m, 5120, 5120);
    for (unsigned n : {384, 512, 1280})
        for (unsigned m : {1, 6, 16}) zip_bench(b, m, n, 5120);
    zip_bench(b, 1, 8192, 2048);
    for (bool eight : {false, true}) projections(b, 2048, 768, 5120, eight);
    attention_parity(b);
    grouped_bench(b, {48, 4096});
    dedup_bench(b, 5, 30);
    for (bool eight : {false, true}) projections(b, 65, 131, 160, eight);
    zip_bench(b, 33, 67, 96);
    grouped_bench(b, {128});
    dedup_bench(b, 49, 96);
    dedup_bench(b, 64, 384);
    dedup_bench(b, 17, 6);
    native_shared_bench(b, 64);
    for (unsigned m : {2, 3, 4, 5, 7, 8}) strided_fp8_bench(b, m, 3, 1024, 4096);
    attention_parity(b, 2048, 3072);
    attention_parity(b, 2048, 4096);
}
