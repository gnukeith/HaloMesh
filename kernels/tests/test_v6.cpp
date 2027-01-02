#include "v6_moe.hpp"
#include "../hip/grouped.hpp"

// Model the four dot2 accumulators and wave32 reduction on a host without gfx11.
static vector<float> project(const vector<hm_bf16> &x, const v6::Matrix &w, bool shared,
                             unsigned width = 32) {
    unsigned k = x.size();
    vector<float> y(w.data.size() * (shared ? 1 : 2) / k);
    vector<float> values(k), scales(k / 32);
    for (unsigned i = 0; i < k; i += 32) {
        float peak = 1.e-4f;
        for (unsigned j = i; j < i + 32; j++) peak = std::max(peak, std::abs(hm::expand(x[j])));
        float s = scales[i / 32] = hm::activation_scale(peak);
        for (unsigned j = i; j < i + 32; j++)
            values[j] = hm::expand(hm::round_e4m3(hm::expand(x[j]) / s));
    }
    for (unsigned r = 0; r < y.size(); r++) {
        float lanes[32]{};
        for (unsigned b = 0; b < k / 32; b++) {
            float part[4]{};
            for (unsigned j = 0; j < 32; j += 2) {
                unsigned i = r * k + b * 32 + j;
                float a = shared ? hm::fp8(w.data[i]) : hm::fp4(w.data[i / 2]);
                float c = shared ? hm::fp8(w.data[i + 1]) : hm::fp4(w.data[i / 2] >> 4);
                part[j / 2 % 4] += a * values[32 * b + j] + c * values[32 * b + j + 1];
            }
            float sum = (part[0] + part[1]) + (part[2] + part[3]);
            unsigned s = (shared ? r / 32 : r) * (k / 32) + b;
            lanes[b % width] += sum * scales[b] * hm::scale(w.scales[s]);
        }
        for (unsigned d = width / 2; d; d /= 2)
            for (unsigned j = 0; j < d; j++) lanes[j] += lanes[j + d];
        y[r] = lanes[0];
    }
    return y;
}

static void accuracy(unsigned m, unsigned h, unsigned k = 5120) {
    v6::Moe p(m, h, k);
    vector<float> got(m * k);
    for (unsigned r = 0; r < m; r++) {
        vector<hm_bf16> x(p.x.begin() + r * k, p.x.begin() + (r + 1) * k);
        unsigned order = hm::expert_order(p.ids.data() + 6 * r, 6);
        if (order == UINT32_MAX) fail("valid expert IDs rejected");
        for (unsigned i = 0; i < 7; i++) {
            unsigned id = i == 6 ? 6 : p.ids[r * 6 + ((order >> (3 * i)) & 7)];
            if (id != i) fail("wrong MoE projection order");
            auto g = project(x, p.w[id][0], id == 6);
            auto u = project(x, p.w[id][1], id == 6);
            vector<hm_bf16> mid(h);
            for (unsigned j = 0; j < h; j++)
                mid[j] = hm::bf16(hm::projected_swiglu(g[j], u[j]) * p.route(r, id));
            auto down = project(mid, p.w[id][2], id == 6, 8);
            for (unsigned j = 0; j < k; j++)
                got[r * k + j] += hm::expand(hm::bf16(down[j]));
        }
    }
    Errors e;
    p.verify(e, got);
    std::printf("host M=%u hidden=%u K=%u max_abs_err=%.9g max_rel_err=%.9g\n",
                m, h, k, e.abs, e.rel);
}

// Bounded binary fractions make the sequential FP32 oracle exact even at K=5120.
static void dense_accuracy(unsigned k) {
    constexpr unsigned rows = 8, cols = 5120;
    std::mt19937 rng(1151);
    vector<hm_bf16> x(rows * k), w(cols * k);
    for (auto *v : {&x, &w})
        for (auto &a : *v) a = ref::bf((int(rng() % 65) - 32) / 32.f);
    auto expected = ref::dense(x, w, k);
    for (unsigned m : {2, 4, 5, 6, 8}) {
        for (unsigned n : {384, 512, 1280, 5120}) {
            vector<float> got(m * n);
            for (unsigned c = 0; c < n; c++) {
                float acc[rows][32][4]{};
                for (unsigned j = 0; j < k; j += 8)
                    for (unsigned r = 0; r < m; r++)
                        hm::dense_accumulate(acc[r][j / 8 % 32], w.data() + c * k + j,
                                             x.data() + r * k + j);
                for (unsigned r = 0; r < m; r++) {
                    float lanes[32];
                    for (unsigned l = 0; l < 32; l++) {
                        auto *a = acc[r][l];
                        lanes[l] = (a[0] + a[1]) + (a[2] + a[3]);
                    }
                    for (unsigned d = 16; d; d /= 2)
                        for (unsigned l = 0; l < d; l++) lanes[l] += lanes[l + d];
                    got[r * n + c] = lanes[0];
                }
            }
            for (unsigned i = 0; i < got.size(); i++) {
                float want = expected[(i / n) * cols + i % n];
                Errors{}.compare(got[i], want);
                if (hm::bf16(got[i]) != ref::bf(want)) fail("wrong dense BF16 rounding");
            }
        }
    }
}

// Exhaust every small projection class and the transitions to the original GEMMs.
// Nonzero initial offsets model subsequent slabs of a long prompt.
static void check_projection_batches() {
    constexpr unsigned count = 512;
    hm_expert experts[count]{};
    unsigned offsets[count + 1]{1234};
    uint8_t markers[count][2];
    for (unsigned i = 0; i < count; ++i) {
        experts[i].w1 = {markers[i], markers[i] + 1};
        experts[i].w2 = {markers[i] + 1, markers[i]};
        offsets[i + 1] = offsets[i] + (i < 66 ? i : i % 33);
    }
    for (bool down : {false, true}) {
        unsigned seen[count]{};
        auto check = [&](const hm::ProjectionBatch &batch, unsigned jobs, unsigned kind) {
            if (!jobs || jobs > hm::ProjectionBatch::capacity) fail("bad projection count");
            for (unsigned i = 0; i < jobs; ++i) {
                const auto &job = batch.items[i];
                unsigned e = 0;
                while (e < count && job.w.data != markers[e] + down) ++e;
                if (e == count || ++seen[e] != 1 || job.w.scales != markers[e] + !down ||
                    job.start != offsets[e] - offsets[0] || job.rows != offsets[e+1] - offsets[e] ||
                    kind != (job.rows == 1 ? 0u : job.rows <= 16 ? 1u : job.rows <= 32 ? 2u : 3u) ||
                    (kind == 3 && jobs != 1)) fail("changed expert placement");
            }
            return HM_OK;
        };
        if (hm::projection_batches(experts, offsets, count, down, check) != HM_OK)
            fail("batch traversal failed");
        for (unsigned i = 0; i < count; ++i)
            if (seen[i] != (offsets[i + 1] != offsets[i])) fail("missing projection");
        unsigned calls = 0;
        auto reject = [&](auto &, unsigned, unsigned) { ++calls; return HM_HIP_ERROR; };
        if (hm::projection_batches(experts, offsets, count, down, reject) != HM_HIP_ERROR || calls != 1)
            fail("continued after launch failure");
    }
}

static void check_routed_down() {
    constexpr unsigned k = 4096, n = 768, count = 10;
    constexpr size_t bytes = count * (k / 32) * HM_GROUP_BYTES;
    alignas(16) uint8_t scratch[bytes + 16]{}, data[n * k / 2]{}, scales[n * k / 32]{};
    alignas(16) float input[count * k]{}, out[count * n]{};
    unsigned error = 0;
    hm_weights matrices[count];
    for (auto &w : matrices) w = {data, scales};
    auto invalid = [&](void *buf, size_t size) {
        return hm::routed_down({nullptr, &error}, input, matrices, out, count, n, k, buf, size)
               == HM_INVALID_ARGUMENT;
    };
    if (!invalid(scratch, bytes - 1) || !invalid(scratch + 1, bytes) ||
        !invalid(nullptr, bytes) || !invalid(input + 4, bytes) || !invalid(out, bytes) ||
        !invalid(data, bytes) || !invalid(scales, bytes))
        fail("unsafe routed down scratch accepted");
    matrices[count - 1].scales = nullptr;
    if (!invalid(scratch, bytes) || error) fail("missing routed down scale accepted");
}

int main() {
    check_projection_batches();
    check_routed_down();
    alignas(16) hm_bf16 x[32]{}, w[32]{}, y[32]{};
    unsigned error = 0;
    hm_context c{nullptr, &error};
    float out[32]{};
    if (hm_bf16_gemv_bf16(c, x, w, y, 1, 31) != HM_INVALID_ARGUMENT ||
        hm_bf16_gemv_bf16(c, x, nullptr, y, 1, 32) != HM_INVALID_ARGUMENT ||
        hm_bf16_gemm(c, x + 1, w, out, 2, 1, 32) != HM_INVALID_ARGUMENT ||
        hm_bf16_gemm_bf16(c, x, w + 1, y, 8, 1, 32) != HM_INVALID_ARGUMENT ||
        hm_bf16_gemm_bf16(c, x, w, y, 0, 1, 32) != HM_INVALID_ARGUMENT ||
        hm_bf16_gemm_bf16(c, x, w + 1, y, 1, 1, 32) != HM_INVALID_ARGUMENT)
        fail("invalid BF16 projection accepted");
    alignas(16) uint8_t data[32]{};
    alignas(16) float input[32]{};
    hm_weights matrices[10];
    for (auto &mat : matrices) mat = {data, data};
    auto routed = [&](unsigned g, unsigned stride, unsigned k) {
        return hm_mxfp4_routed_gemv_f32(c, input, matrices, out, g, 1, k, stride);
    };
    if (routed(0, 0, 32) != HM_INVALID_ARGUMENT || routed(11, 0, 32) != HM_INVALID_ARGUMENT ||
        routed(10, 1, 32) != HM_INVALID_ARGUMENT || routed(10, 0, 31) != HM_INVALID_ARGUMENT)
        fail("invalid routed GEMV shape accepted");
    matrices[9].scales = nullptr;
    if (routed(10, 32, 32) != HM_INVALID_ARGUMENT) fail("missing last expert scale accepted");
    matrices[9] = {data + 1, data};
    if (routed(10, 0, 32) != HM_INVALID_ARGUMENT) fail("misaligned last expert accepted");
    auto grouped = [&](unsigned g, unsigned n, unsigned k) {
        return hm_fp8_ue8m0_grouped_gemv_bf16(c, x, {data, data}, y, g, n, k);
    };
    if (grouped(0, 1, 32) != HM_INVALID_ARGUMENT || grouped(3, 1, 31) != HM_INVALID_ARGUMENT ||
        grouped(65536, 1, 32) != HM_INVALID_ARGUMENT ||
        grouped(3, INT32_MAX, UINT32_MAX - 31) != HM_INVALID_ARGUMENT)
        fail("invalid grouped projection accepted");
    alignas(16) hm_expert experts[7]{};
    const unsigned split[]{17, 18, 20}, inverted[]{17, 21, 20};
    experts[0].w1 = experts[1].w1 = {data, data};
    auto project = [&](const unsigned *bounds, unsigned count, unsigned rows, unsigned down) {
        return hm_mxfp4_experts_f32(c, input, experts, bounds, count, out, rows, 32, 32, down);
    };
    if (project(split, 0, 3, 0) != HM_INVALID_ARGUMENT ||
        project(split, 2, 2, 0) != HM_INVALID_ARGUMENT ||
        project(inverted, 2, 3, 0) != HM_INVALID_ARGUMENT ||
        project(split, 2, 3, 1) != HM_INVALID_ARGUMENT ||
        project(split, 2, 3, 2) != HM_INVALID_ARGUMENT ||
        project(nullptr, 2, 3, 0) != HM_INVALID_ARGUMENT)
        fail("invalid expert projection accepted");
    experts[1].w1.scales = nullptr;
    if (project(split, 2, 3, 0) != HM_INVALID_ARGUMENT) fail("partial expert list accepted");
    experts[0] = experts[1] = {};
    unsigned ids[6]{};
    float routes[6]{};
    hm_moe p{x, experts, ids, routes, data, out, 1, 32, 32, 6, 1000};
    if (hm_moe_persistent_fast(c, p, 0) != HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast(c, p, 65536) != HM_INVALID_ARGUMENT)
        fail("invalid cooperative block count accepted");
    for (unsigned n : {5, 513}) {
        p.experts = n;
        if (hm_moe_persistent_fast(c, p, 1) != HM_INVALID_ARGUMENT)
            fail("invalid expert count accepted");
    }
    p.experts = 6;
    p.m = 17;
    if (hm_moe_persistent_fast(c, p, 1) != HM_INVALID_ARGUMENT || error)
        fail("invalid MoE batch queued");
    for (unsigned i = 0; i < 4 * 256; i++)
        if (!v6::fp8_matches(i)) fail("packed FP8 decode or NaN flag mismatch");
    unsigned sparse[] = {1, 511, 20, 0, 85, 2};
    if (hm::expert_order(sparse, 512) == UINT32_MAX ||
        hm::expert_order(sparse, 511) != UINT32_MAX)
        fail("wrong expert ID bounds");
    sparse[5] = 1;
    if (hm::expert_order(sparse, 512) != UINT32_MAX) fail("duplicate expert accepted");
    for (unsigned k : {256, 1280, 5120}) dense_accuracy(k);
    for (unsigned m : {1, 6})
        for (unsigned h : {768, 64, 1280}) accuracy(m, h);
    for (unsigned m : {2, 8}) accuracy(m, 768);
    for (unsigned m : {3, 4, 5, 7}) accuracy(m, 1056, 96);
    accuracy(16, 2272, 32);
    accuracy(1, 32, 15456);
}
