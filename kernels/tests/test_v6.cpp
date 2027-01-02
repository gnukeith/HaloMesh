#include "v6_moe.hpp"
#include "../hip/selection.hpp"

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

int main() {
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
    hm_weights table[16 * 10];
    for (auto &mat : table) mat = {data, data};
    auto batch = [&](unsigned rows, unsigned groups, unsigned stride) {
        return hm_mxfp4_routed_rows_f32(c, input, table, out, rows, groups, 1, 32, stride);
    };
    if (batch(0, 10, 0) != HM_INVALID_ARGUMENT || batch(17, 1, 32) != HM_INVALID_ARGUMENT ||
        batch(2, 11, 32) != HM_INVALID_ARGUMENT || batch(16, 10, 1) != HM_INVALID_ARGUMENT)
        fail("invalid routed batch accepted");
    table[159].scales = nullptr;
    if (batch(16, 10, 0) != HM_INVALID_ARGUMENT) fail("missing final routed scale accepted");
    table[39].data = data + 1;
    if (batch(4, 10, 32) != HM_INVALID_ARGUMENT) fail("misaligned final routed matrix accepted");
    auto grouped = [&](unsigned g, unsigned n, unsigned k) {
        return hm_fp8_ue8m0_grouped_gemv_bf16(c, x, {data, data}, y, g, n, k);
    };
    if (grouped(0, 1, 32) != HM_INVALID_ARGUMENT || grouped(3, 1, 31) != HM_INVALID_ARGUMENT ||
        grouped(65536, 1, 32) != HM_INVALID_ARGUMENT ||
        grouped(3, INT32_MAX, UINT32_MAX - 31) != HM_INVALID_ARGUMENT)
        fail("invalid grouped projection accepted");
    alignas(16) hm_expert experts[7]{};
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
