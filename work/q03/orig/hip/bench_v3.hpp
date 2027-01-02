// Included by the benchmark only. Reuse its buffers, event timing and failure path.
void rows_bench(Bench &b, int m) {
    constexpr int n = 768, k = 5120;
    auto x = inputs(m * k);
    Matrix w(n, k, false);
    w.scales[31] = 119;
    ref::Scales s(w.scales);
    auto want = ref::project(x, w.data, w.scales, n, k, false);
    Buffer<hm_bf16> dx(x);
    Buffer<uint8_t> dw(w.data), ds(w.scales), scratch(m * k / 32 * HM_GROUP_BYTES),
        values(s.values);
    Buffer<unsigned> codes(s.codes), pages(s.pages);
    Buffer<hm_exceptions> index(s.index);
    Buffer<float> y(m * n);
    for (bool compressed : {false, true}) {
        hm_weights weights{dw.p, compressed ? nullptr : ds.p};
        hm_scales2 lut{};
        if (compressed) lut = {codes.p, s.lut, pages.p, index.p, values.p};
        size_t size = compressed ? (codes.size + pages.size) * 4 +
                                       index.size * sizeof(hm_exceptions) + values.size
                                 : ds.size;
        b.run(
            compressed ? "mxfp4_2b_scale" : "mxfp4_rows", m, n, k,
            2 * x.size() + dw.size + size + 4 * y.size, 2ull * m * n * k,
            [&] {
                check(hm_quantize_rows(b.ctx, dx.p, scratch.p, m, k));
                return hm_mxfp4_rows(b.ctx, scratch.p, weights, lut, y.p, m, n, k);
            },
            [&](Errors &e) {
                auto got = y.read();
                for (size_t i = 0; i < got.size(); i++) e.compare(got[i], want[i], 3.e-4f, 2.e-5f);
            });
    }
}

void dense_bench(Bench &b) {
    constexpr int n = 1024, k = 1024, m = 512;
    auto x = inputs(m * k), w = inputs(n * k);
    // Binary fractions keep the FP32 sums exact independent of WMMA reduction order.
    for (auto *v : {&x, &w})
        for (auto &a : *v) a = ref::bf(std::round(ref::expand(a) * 32) / 32);
    Buffer<hm_bf16> dx(x), dw(w);
    Buffer<float> y(n), prefill(m * n);
    auto want = ref::dense(x, w, k);
    size_t io = 2 * k + 4 * n;
    b.run(
        "bf16_gemm_stride24", m, n, k, 2 * (x.size() + w.size()) + 4 * prefill.size,
        2ull * m * n * k, [&] { return hm_bf16_gemm(b.ctx, dx.p, dw.p, prefill.p, m, n, k); },
        [&](Errors &e) {
            // gfx1151 v_wmma_f32_16x16x16_bf16 internal accumulator rounding can differ by 1 ULP
            // from sequential FP32 accumulation even on 1/32 binary fractions (measured 4.77e-7).
            auto got = prefill.read();
            for (size_t i = 0; i < got.size(); i++) e.compare(got[i], want[i], 1.e-5f, 1.e-5f);
        });
    want.resize(n);
    b.run(
        "bf16_gemv", 1, n, k, io + 2 * w.size(), 2 * n * k,
        [&] { return hm_bf16_gemv(b.ctx, dx.p, dw.p, y.p, n, k); },
        [&](Errors &e) { e.exact(y.read(), want); });
    ref::Zip z(w);
    Buffer<uint8_t> sm(z.sm), esc(z.escape);
    Buffer<unsigned> planes(z.planes), prefix(z.prefix);
    hm_zip3 zip{sm.p, planes.p, prefix.p, esc.p, 120};
    b.run(
        "zipserv_3b", 1, n, k, io + sm.size + esc.size + 4 * (planes.size + prefix.size), 2 * n * k,
        [&] { return hm_zip3_gemv(b.ctx, dx.p, zip, y.p, n, k); },
        [&](Errors &e) { e.exact(y.read(), want); });

    Matrix base(n, k, true);
    auto a = random_floats(32 * k), lora = random_floats(32 * n);
    for (auto &v : a) v *= 0x1p-9f;
    auto merged = ref::merge(base.data, base.scales, a, lora, k);
    vector<hm_exceptions> patches(64, {0, 1});
    vector<unsigned> directory(merged.size() / 1024, 32);
    directory[0] = 0;
    Buffer<unsigned> pages(directory);
    patches[0] = {1, 0};
    merged[0] = ref::bf(1.75f);
    Buffer<hm_bf16> original(merged), patch(vector<hm_bf16>{merged[0], 0});
    Buffer<hm_exceptions> exceptions(patches);
    Buffer<uint8_t> data(base.data), scales(base.scales);
    Buffer<float> da(a), db(lora), reference(n);
    hm_mode_a mode{{data.p, scales.p}, da.p, db.p, pages.p, exceptions.p, patch.p,
                   32, 1.f, pages.size, exceptions.size, patch.size};
    check(hm_bf16_gemv(b.ctx, dx.p, original.p, reference.p, n, k));
    auto raw = reference.read();
    x.resize(k);
    auto cpu = ref::dense(x, merged, k);
    b.run(
        "mode_a_fp8_lora", 1, n, k,
        io + base.bytes() + 4 * (a.size() + lora.size()) + sizeof(hm_exceptions) * patches.size() +
            4 + 4 * directory.size(),
        2 * n * k, [&] { return hm_mode_a_gemv(b.ctx, dx.p, mode, y.p, n, k); },
        [&](Errors &e) {
            auto got = y.read();
            e.exact(got, raw);
            for (int i = 0; i < n; i++) e.compare(got[i], cpu[i], 3.e-4f, 2.e-5f);
        });
}

void index_bench(Bench &b) {
    constexpr unsigned n = 16403;
    vector<uint8_t> q(32 * 68), k(n * 68);
    for (auto *v : {&q, &k})
        for (size_t i = 0; i < v->size(); i++) (*v)[i] = i % 68 < 64 ? rng() : 124 + rng() % 2;
    vector<float> weights(32);
    for (auto &w : weights) w = (int(rng() % 3) - 1) / 32.f;
    vector<float> want(n);
    for (unsigned i = 0; i < n; i++) want[i] = ref::index(q.data(), &k[i * 68], weights.data());
    Buffer<uint8_t> dq(q), dk(k), mask((n + 7) / 8);
    Buffer<unsigned> lengths(vector<unsigned>{n});
    Buffer<float> dw(weights), y(n);
    Buffer<int> ids(512);
    hm_index p{dq.p, dk.p, dw.p, lengths.p, nullptr, y.p, 1, n, {}, nullptr};
    size_t bytes = hm_select_scratch_bytes(1, n, 0);
    Buffer<unsigned> scratch(bytes / 4), blocks(HM_TOP_BLOCKS);
    hm_selection select{y.p, lengths.p, nullptr, ids.p, mask.p, blocks.p, 1, n, scratch.p, bytes};
    // Integer matrix operations are reported separately from floating-point throughput.
    b.run(
        "indexer_iu8", 1, n, 128, q.size() + k.size() + 4 * (n + 33), 0,
        [&] { return hm_index_iu8(b.ctx, p); }, [&](Errors &e) { e.exact(y.read(), want); });
    b.run(
        "top512_blocks2048", 1, n, 8, 4 * (n + 513 + HM_TOP_BLOCKS) + mask.size, 0,
        [&] { return hm_select_tiled(b.ctx, select); },
        [&](Errors &e) {
            e.exact(ids.read(), ref::best(want, 512));
            auto expected = ref::blocks(want, n);
            e.exact(mask.read(), expected);
            vector<unsigned> list;
            for (unsigned i = 0; i < expected.size(); ++i)
                if (expected[i]) list.push_back(i);
            e.exact(blocks.read(), list);
        });

    // Use a different query weighting for the downstream layer.
    for (float &v : weights) v = -v;
    Buffer<float> next(weights), compact(HM_CANDIDATE_KEYS);
    p.weights = next.p;
    p.candidates = mask.p;
    check(hm_index_iu8(b.ctx, p));
    auto dense = y.read();
    auto keep = ref::blocks(want, n);
    for (unsigned i = 0; i < n; ++i) {
        want[i] = keep[i / 8] ? ref::index(q.data(), &k[i * 68], weights.data()) : -INFINITY;
        if (dense[i] != want[i]) fail("dense mask mismatch");
    }
    p.candidates = nullptr;
    p.candidate_ids = blocks.p;
    p.logits = compact.p;
    select = {compact.p, lengths.p, blocks.p, ids.p, nullptr, nullptr, 1, n, scratch.p, bytes};
    b.run(
        "index_compact_select", 1, n, 128, q.size() + (HM_CANDIDATE_KEYS - (8 - n % 8) % 8) * 68 +
            4 * (HM_TOP_BLOCKS + HM_TOP_TOKENS + 33), 0,
        [&] {
            check(hm_index_iu8(b.ctx, p));
            return hm_select_tiled(b.ctx, select);
        },
        [&](Errors &e) {
            e.exact(ids.read(), ref::best(want, 512));
            auto list = blocks.read();
            auto scores = compact.read();
            for (unsigned i = 0; i < scores.size(); ++i) {
                unsigned pos = 8 * list[i / 8] + i % 8;
                if (scores[i] != (pos < n ? want[pos] : -INFINITY)) fail("compact score mismatch");
            }
        });
}

void attention_bench(Bench &b, unsigned m, unsigned h = 8, unsigned width = 128) {
    unsigned n = width;
    auto q = inputs(m * h * 512), kv = inputs(n * 512);
    for (auto *v : {&q, &kv})
        for (auto &a : *v) a = ref::bf(std::round(ref::expand(a) * 8) / 8);
    vector<int> ids(m * width);
    vector<unsigned> pos(m);
    vector<uint16_t> tree(m);
    for (unsigned r = 0; r < m; r++) {
        std::iota(ids.begin() + r * width, ids.begin() + (r + 1) * width, 0);
        pos[r] = r + n - 16;
        tree[r] = (1u << (r % 16 + 1)) - 1;
    }
    vector<float> sink(h, .5f);
    hm_attention p{
        q.data(), kv.data(), ids.data(), pos.data(), sink.data(), m <= 16 ? tree.data() : nullptr,
        nullptr,  m,         h,          n,          width,       2,
        n - 16, {}, nullptr, 0};
    auto want = ref::attention(p);
    Buffer<hm_bf16> dq(q), dk(kv);
    Buffer<int> di(ids);
    Buffer<unsigned> dp(pos);
    Buffer<float> ds(sink);
    Buffer<uint16_t> mask(tree);
    Buffer<uint8_t> out(want.size());
    p.q = dq.p;
    p.kv = dk.p;
    p.indices = di.p;
    p.positions = dp.p;
    p.sink = ds.p;
    p.tree = m <= 16 ? mask.p : nullptr;
    p.output = out.p;
    b.run(
        h == 8 ? "sparse_mla" : "sparse_mla_24h", m, n, 512,
        2 * (q.size() + kv.size()) + out.size + 4 * (ids.size() + m + h) + (p.tree ? 2 * m : 0),
        4ull * m * h * n * 512, [&] { return hm_sparse_mla(b.ctx, p); },
        [&](Errors &e) {
            auto got = out.read();
            if (h < 16) {
                e.exact(got, want);
                return;
            }
            if (got.size() != want.size()) fail("output length mismatch");
            // Multi-head WMMA reassociates 16-wide FP32 dots vs scalar ref::attention;
            // verify identical block scales and <= 1 E4M3/BF16 step per channel.
            for (unsigned row = 0; row < m * h; ++row) {
                const uint8_t *g = got.data() + size_t(row) * HM_WINDOW_BYTES;
                const uint8_t *w = want.data() + size_t(row) * HM_WINDOW_BYTES;
                for (unsigned sg = 0; sg < 16; ++sg) {
                    if (g[512 + sg] != w[512 + sg]) fail("multi-head MLA scale mismatch");
                    float sc = hm::scale(w[512 + sg]);
                    for (unsigned j = 0; j < 32; ++j) {
                        unsigned idx = sg * 32 + j;
                        if (g[idx] == w[idx]) continue;
                        float gv = hm::fp8(g[idx]) * sc;
                        float wv = hm::fp8(w[idx]) * sc;
                        uint8_t mag = w[idx] & 127;
                        float e4_step =
                            (hm::fp8(mag < 126 ? mag + 1 : 126) - hm::fp8(mag)) * sc;
                        // One BF16 ULP at the 32-channel block peak (448 * sc) is 4 * sc.
                        e.compare(gv, wv, std::min(5.e-3f, std::max(e4_step, 4.f * sc)));
                    }
                }
            }
        });
}
void compressor_bench(Bench &b) {
    constexpr unsigned m = 16;
    auto kv = random_floats(2 * m * 512), gate = random_floats(2 * m * 512);
    auto x = inputs(m * 512), w = inputs(512);
    Buffer<float> data(kv), g(gate);
    Buffer<hm_bf16> dx(x), norm(w), y(m * 512);
    for (unsigned ratio : {1, 2}) {
        auto want = ratio == 2 ? ref::compress(kv, gate, w) : ref::rms(x, w, 1.e-6f);
        const void *values = ratio == 2 ? static_cast<const void *>(data.p) : dx.p;
        b.run(
            "compressor", m, 512, ratio,
            (ratio == 1 ? 2 * x.size() : 8 * kv.size()) + 2 * (w.size() + y.size), 0,
            [&] {
                return hm_compress(b.ctx, values, ratio == 2 ? g.p : nullptr, norm.p, y.p, m, ratio,
                                   1.e-6f);
            },
            [&](Errors &e) { e.exact(y.read(), want); });
    }
}

struct DeviceMatrix {
    Buffer<uint8_t> data, scales;
    explicit DeviceMatrix(const Matrix &w) : data(w.data), scales(w.scales) {}
    hm_weights get() const { return {data.p, scales.p}; }
};

void cancellation_check(Bench &b) {
    constexpr unsigned k = 768, h = 32;
    vector<uint8_t> gate(h * k / 2), up(gate.size()), scales(k, 127);
    gate[0] = gate[16] = up[0] = 2;
    gate[32] = 10;
    scales[0] = scales[2] = 152;
    Buffer<uint8_t> g(gate), u(up), gs(scales), us(vector<uint8_t>(k, 127)),
        down(vector<uint8_t>(16 * k, 2)), zeros(vector<uint8_t>(h * k)),
        shared_scales(vector<uint8_t>(k / 32, 127));
    Buffer<hm_bf16> dx(vector<hm_bf16>(k, ref::bf(1))), fused(h);
    hm_expert routed{{g.p, gs.p}, {u.p, us.p}, {down.p, us.p}};
    check(hm_mxfp4_gemv_bf16(b.ctx, dx.p, routed.w1, routed.w3, fused.p, HM_BF16, h, k));
    Errors e;
    e.exact(fused.read(), vector<hm_bf16>(h));
    vector<hm_expert> experts(6, routed);
    hm_weights zero{zeros.p, shared_scales.p};
    experts.push_back({zero, zero, zero});
    Buffer<hm_expert> de(experts);
    Buffer<unsigned> ids(vector<unsigned>{0, 1, 2, 3, 4, 5});
    Buffer<float> routes(vector<float>(6, 1.f)), out(k);
    Buffer<uint8_t> scratch((k + 7 * h) / 32 * HM_GROUP_BYTES + 7 * sizeof(unsigned));
    hm_moe p{dx.p, de.p, ids.p, routes.p, scratch.p, out.p, 1, k, h, 6, 1u << 26};
    check(hm_moe_persistent(b.ctx, p, 8));
    e.exact(out.read(), vector<float>(k));
    if (b.error.read()[0]) fail("cancellation input rejected");
    Buffer<unsigned> invalid(vector<unsigned>{6, 1, 2, 3, 4, 5});
    p.ids = invalid.p;
    check(hm_moe_persistent(b.ctx, p, 8));
    if (b.error.read()[0] != HM_INVALID_ARGUMENT) fail("lost first MoE error");
    check(hipMemset(b.error.p, 0, sizeof(unsigned)));
}

void moe_bench(Bench &b) {
    constexpr unsigned k = 5120, h = 768;
    auto x = inputs(k);
    vector<unsigned> ids{4, 0, 5, 1, 2, 3};
    vector<float> routes{.125f, .25f, .375f, .125f, .25f, .375f};
    vector<float> expected(k);
    Buffer<hm_bf16> dx(x);
    Buffer<float> dr(routes), y(k);
    Buffer<unsigned> di(ids);
    vector<hm_expert> experts;
    std::array<std::optional<DeviceMatrix>, 21> storage;
    size_t bytes = k * 6 + 6 * 8;
    for (unsigned id = 0; id <= 6; id++) {
        bool shared = id == 6;
        Matrix gate(h, k, shared), up(h, k, shared), down(k, h, shared);
        float route = shared ? 1.f : routes[std::find(ids.begin(), ids.end(), id) - ids.begin()];
        ref::expert(x, gate, up, down, h, shared, route, expected);
        bytes += gate.bytes() + up.bytes() + down.bytes();
        experts.push_back({storage[id * 3].emplace(gate).get(),
                           storage[id * 3 + 1].emplace(up).get(),
                           storage[id * 3 + 2].emplace(down).get()});
    }
    Buffer<hm_expert> de(experts);
    Buffer<uint8_t> scratch((k + 7 * h) / 32 * HM_GROUP_BYTES + 7 * sizeof(unsigned));
    hm_moe p{dx.p, de.p, di.p, dr.p, scratch.p, y.p, 1, k, h, 6, 1u << 26};
    b.run(
        "fused_persistent_moe", 1, h, k, bytes, 7ull * 6 * h * k,
        [&] { return hm_moe_persistent(b.ctx, p, 160); },
        [&](Errors &e) { e.exact(y.read(), expected); });
}

using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
__global__ void k_bf16_peak_8acc(const B16 *in, F8 *out, int groups) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    B16 a = in[t % 16], b = in[16 + t % 16];
    F8 sum[8];
#pragma unroll
    for (int i = 0; i < 8; i++) sum[i] = out[t * 8 + i];
    for (int j = 0; j < groups; j++) {
#pragma unroll
        for (int i = 0; i < 32; i++)
            sum[i % 8] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, sum[i % 8]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) out[t * 8 + i] = sum[i];
}
void peak_bench(Bench &b) {
    constexpr int threads = 256 * 160, iters = 1024;
    Buffer<hm_bf16> in(vector<hm_bf16>(32 * 16, ref::bf(1)));
    vector<float> seed(threads * 64);
    for (unsigned i = 0; i < seed.size(); i++) seed[i] = i % 64;
    Buffer<float> out(seed);
    b.run(
        "k_bf16_peak_8acc", threads / 32, 8, iters, 2 * in.size + 8 * out.size,
        size_t(threads / 32) * 8 * iters * 8192,
        [&] {
            k_bf16_peak_8acc<<<threads / 256, 256>>>(reinterpret_cast<const B16 *>(in.p),
                                                     reinterpret_cast<F8 *>(out.p), iters / 4);
            return hipGetLastError();
        },
        [&](Errors &e) {
            auto got = out.read();
            for (size_t i = 0; i < seed.size(); i++) e.compare(got[i], seed[i] + 14 * iters * 16);
        });
}

// A cooperative capture exercises the bucket choice and timeout/fatal paths.
// A device-only loopback does not establish NIC coherence.
__global__ void graph_probe(unsigned *words, unsigned bucket) {
    if (!threadIdx.x) {
        hm::publish(words, bucket);
        words[3] = hm::await_completion(words + 1, words + 2, bucket, 32);
    }
}
void graph_check() {
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Buffer<unsigned> words(vector<unsigned>{0, 6, 0, 0});
    hm::StepGraphs graphs;
    check(graphs.capture(stream, [&](hipStream_t s, unsigned bucket) {
        void *args[] = {&words.p, &bucket};
        return hipLaunchCooperativeKernel(reinterpret_cast<const void *>(graph_probe), dim3(1),
                                          dim3(32), args, 0, s);
    }));
    hipEvent_t end;
    check(hipEventCreate(&end));
    for (unsigned i = 0; i < 3; i++) {
        if (i == 2) check(hipMemsetAsync(words.p + 2, 1, 4, stream));
        check(graphs.replay(i == 1 ? 7 : 5, stream));
        check(hipEventRecord(end, stream));
        check(hipEventSynchronize(end));
        auto result = words.read();
        if (result[0] != (i == 1 ? 8u : 6u) || result[3] != (i == 0))
            fail("graph doorbell mismatch");
    }
    check(hipEventDestroy(end));
    check(hipStreamDestroy(stream));
}
