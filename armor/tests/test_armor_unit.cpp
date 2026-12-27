#include "../src/json.hpp"
#include "../src/kernels.hpp"
#include "../src/model.hpp"
#include "../src/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

static void bf16_rounding() {
    CHECK(hm::kernels::f32_to_bf16(1.0f) == 0x3f80);
    CHECK(hm::kernels::f32_to_bf16(-1.0f) == 0xbf80);
    CHECK(hm::kernels::f32_to_bf16(1.00390625f) == 0x3f80); // tie to even
    CHECK(hm::kernels::f32_to_bf16(1.01171875f) == 0x3f82);
    CHECK(hm::kernels::bf16_to_f32(0x3f80) == 1.0f);
}

static void matmul_parity() {
    const int shapes[][3] = {{1, 1, 1}, {3, 5, 31}, {4, 17, 33}, {2, 8, 64}, {7, 13, 257},
                             {19, 65, 513}, {32, 96, 256}, {149, 64, 600}};
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const auto &sh : shapes) {
        int m = sh[0], n = sh[1], k = sh[2];
        std::vector<uint16_t> a(size_t(m) * k), w(size_t(n) * k);
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w) x = hm::kernels::f32_to_bf16(dist(rng));
        std::vector<float> fast(size_t(m) * n), packed(size_t(m) * n), ref(size_t(m) * n);
        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
        hm::kernels::matmul_bf16(a.data(), w.data(), fast.data(), m, n, k, 4);
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), packed.data(), m, n, k, 4);
        hm::kernels::matmul_fp32_ref(a.data(), w.data(), ref.data(), m, n, k);
        float max_err = 0.0f, max_packed_err = 0.0f;
        for (size_t i = 0; i < fast.size(); ++i) {
            max_err = std::max(max_err, std::fabs(fast[i] - ref[i]));
            max_packed_err = std::max(max_packed_err, std::fabs(packed[i] - ref[i]));
        }
        const float tol = 2e-3f * std::max(1.0f, std::sqrt(float(k)));
        CHECK(max_err < tol);
        CHECK(max_packed_err < tol);
    }
    // Fused SwiGLU + pack-A parity against unfused matmul_fp32_ref -> silu*y -> BF16 -> matmul_fp32_ref.
    {
        const int m = 19, h = 64, inter = 96, out_n = 32;
        std::vector<uint16_t> a(size_t(m) * h), w1(size_t(inter) * h), w3(size_t(inter) * h),
            w2(size_t(out_n) * inter);
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng) * 0.5f);
        for (auto &x : w1) x = hm::kernels::f32_to_bf16(dist(rng) * 0.5f);
        for (auto &x : w3) x = hm::kernels::f32_to_bf16(dist(rng) * 0.5f);
        for (auto &x : w2) x = hm::kernels::f32_to_bf16(dist(rng) * 0.5f);

        std::vector<uint16_t> w1p(hm::kernels::packed_bf16_elems(inter, h));
        std::vector<uint16_t> w3p(hm::kernels::packed_bf16_elems(inter, h));
        std::vector<uint16_t> w2p(hm::kernels::packed_bf16_elems(out_n, inter));
        hm::kernels::pack_bf16_n32k2(w1.data(), w1p.data(), inter, h);
        hm::kernels::pack_bf16_n32k2(w3.data(), w3p.data(), inter, h);
        hm::kernels::pack_bf16_n32k2(w2.data(), w2p.data(), out_n, inter);

        std::vector<uint32_t> ap_h(hm::kernels::packed_a_u32_elems(m, h));
        std::vector<uint32_t> ap_i(hm::kernels::packed_a_u32_elems(m, inter));
        hm::kernels::pack_a_m12k2_bf16(a.data(), ap_h.data(), m, h, 4);
        hm::kernels::ffn_swiglu_pack_a(ap_h.data(), w1p.data(), w3p.data(), ap_i.data(), m, inter,
                                       h, 4);
        std::vector<float> fused_out(size_t(m) * out_n, 0.0f);
        hm::kernels::matmul_bf16_packed_ap(ap_i.data(), w2p.data(), fused_out.data(), m, out_n,
                                           inter, 4);

        std::vector<float> p1(size_t(m) * inter), p3(size_t(m) * inter), ref_out(size_t(m) * out_n);
        hm::kernels::matmul_fp32_ref(a.data(), w1.data(), p1.data(), m, inter, h);
        hm::kernels::matmul_fp32_ref(a.data(), w3.data(), p3.data(), m, inter, h);
        std::vector<uint16_t> mid_bf16(size_t(m) * inter);
        for (size_t i = 0; i < p1.size(); ++i) {
            float x = p1[i];
            float sig = 1.0f / (1.0f + std::exp(-x));
            mid_bf16[i] = hm::kernels::f32_to_bf16(x * sig * p3[i]);
        }
        hm::kernels::matmul_fp32_ref(mid_bf16.data(), w2.data(), ref_out.data(), m, out_n, inter);
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref_out.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(fused_out[i] - ref_out[i]));
        CHECK(max_diff < 5e-2f);
    }
    // Exact small case: all ones, K=64 -> 64.
    std::vector<uint16_t> one(64 * 4, hm::kernels::f32_to_bf16(1.0f));
    std::vector<float> out(4 * 4, 0.0f);
    hm::kernels::matmul_bf16(one.data(), one.data(), out.data(), 4, 4, 64, 2);
    for (float v : out) CHECK(v == 64.0f);
}

static void set_mask_semantics() {
    using hm::d1::LayerType;
    // State tokens 0..4, question 1 tokens 5..7, question 2 tokens 8..9.
    std::vector<int> q = {-1, -1, -1, -1, -1, 1, 1, 1, 2, 2};
    const size_t s = 5;
    const int *qp = q.data();
    // Full attention ("set"): state sees all; a question sees the state and its own question only.
    CHECK(hm::d1::attention_allows(LayerType::Full, 0, 9, s, qp, 256));
    CHECK(hm::d1::attention_allows(LayerType::Full, 5, 0, s, qp, 256));
    CHECK(hm::d1::attention_allows(LayerType::Full, 5, 7, s, qp, 256));
    CHECK(!hm::d1::attention_allows(LayerType::Full, 5, 8, s, qp, 256));
    CHECK(!hm::d1::attention_allows(LayerType::Full, 8, 5, s, qp, 256));
    CHECK(hm::d1::attention_allows(LayerType::Full, 8, 9, s, qp, 256));
    // Sliding attention stays causal within the window.
    CHECK(!hm::d1::attention_allows(LayerType::Sliding, 5, 6, s, qp, 4));
    CHECK(hm::d1::attention_allows(LayerType::Sliding, 5, 4, s, qp, 4));
    CHECK(hm::d1::attention_allows(LayerType::Sliding, 10 - 5, 10 - 8, s, qp, 4)); // diff 3 < 4
    CHECK(!hm::d1::attention_allows(LayerType::Sliding, 10 - 5, 10 - 9, s, qp, 4)); // diff 4 == window
    // Single-question "set" packs are all-to-all on full layers.
    std::vector<int> one = {-1, -1, 1, 1};
    CHECK(hm::d1::attention_allows(LayerType::Full, 2, 3, 2, one.data(), 256));
    CHECK(hm::d1::attention_allows(LayerType::Full, 3, 0, 2, one.data(), 256));
}

static void json_pretty() {
    hm::json::Value v = hm::json::parse(
        "{\"state\":{\"trusted_user_request\":\"Delete x\",\"proposed_tool_calls\":[{\"call_id\":\"c1\","
        "\"tool\":\"fs.delete\",\"arguments\":{\"path\":\"/srv/x\"}}]}}");
    std::string got = hm::json::dump_pretty(v);
    const char *want =
        "{\n"
        "  \"state\": {\n"
        "    \"trusted_user_request\": \"Delete x\",\n"
        "    \"proposed_tool_calls\": [\n"
        "      {\n"
        "        \"call_id\": \"c1\",\n"
        "        \"tool\": \"fs.delete\",\n"
        "        \"arguments\": {\n"
        "          \"path\": \"/srv/x\"\n"
        "        }\n"
        "      }\n"
        "    ]\n"
        "  }\n"
        "}";
    CHECK(got == want);
    // Escaping matches Python json.dumps(ensure_ascii=False).
    hm::json::Value s = hm::json::parse("\"a\\n\\\"b\\\\ \\u001f\"");
    CHECK(hm::json::escape_string(s.string()) == "\"a\\n\\\"b\\\\ \\u001f\"");
}

static void write_raw_st(const std::string &path, const std::string &hdr, size_t payload_bytes) {
    uint64_t hlen = uint64_t(hdr.size());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(&hlen), 8);
    f.write(hdr.data(), std::streamsize(hdr.size()));
    std::vector<char> zeros(payload_bytes, 0);
    if (payload_bytes) f.write(zeros.data(), std::streamsize(payload_bytes));
    CHECK(f.good());
}

static void safetensors_bounds_hardening() {
    std::string p = "/tmp/hm_armor_st_test_" + std::to_string(::getpid()) + ".safetensors";
    hm::st::Header h;
    std::string err;

    // 1. Negative data_offsets wrapping out.data_base + tensor.end past file_size.
    std::string neg = R"({"w":{"dtype":"BF16","shape":[2048],"data_offsets":[-8192,-4096]}})";
    neg.resize(4088, ' ');
    write_raw_st(p, neg, 0);
    CHECK(!hm::st::read_header(p, h, err));

    // 2. Shape multiplication wrapping uint64_t to 0.
    write_raw_st(p, R"({"w":{"dtype":"BF16","shape":[4611686018427387904,4],"data_offsets":[0,0]}})", 0);
    CHECK(!hm::st::read_header(p, h, err));

    // 3. elements * elem_size wrapping uint64_t to 0.
    write_raw_st(p, R"({"w":{"dtype":"BF16","shape":[2147483648,4294967296],"data_offsets":[0,0]}})", 0);
    CHECK(!hm::st::read_header(p, h, err));

    // 4. Valid small tensor still parses.
    write_raw_st(p, R"({"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}})", 8);
    CHECK(hm::st::read_header(p, h, err));
    CHECK(h.tensors.count("w") == 1);

    ::unlink(p.c_str());
}

int main() {
    bf16_rounding();
    matmul_parity();
    set_mask_semantics();
    json_pretty();
    safetensors_bounds_hardening();
    std::printf("armor_unit: ok\n");
    return 0;
}
