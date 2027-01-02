#include "graph_bias.hpp"
#include "integration.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace hm::audio::xdna2;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

int main(int argc, char **argv) {
    CohereWeightPlan plan;
    std::string detail;
    GemmBank bank;
    CHECK(build_cohere_weight_plan(true, plan, detail));
    CHECK(plan_bias_pairs(plan, bank.fused, detail) && bank.fused.size() == 221);
    CHECK(bank.fused.at("encoder.pre_encode.conv.0.weight").k == 9);
    CHECK(!bank.fused.contains("encoder.layers.0.self_attn.linear_q.weight"));
    CHECK(!bank.fused.contains("encoder.pre_encode.conv.2.weight"));
    uint64_t fused = 0, replaced = 0;
    for (const auto &[name, pair] : bank.fused) {
        bias::Layout shape{1, 16, pair.k, pair.n == 14965 ? 15104u : pair.n};
        fused += pinned_size(shape.b_bytes());
        if (pair.matrix->rank < 4) replaced += pinned_size(2 * shape.n * shape.k);
    }
    std::printf("Slot 8 packed B %llu bytes replacing %llu bytes\n",
                (unsigned long long)fused, (unsigned long long)replaced);
    std::string why;
    for (unsigned cols : {1, 2}) {
        for (auto [k, n] : kBiasShapes) {
            const bias::Layout l{cols, 16, k, n};
            CHECK(l.valid());
            std::vector<uint16_t> src(l.logical_n() * k), bias(l.logical_n()), packed;
            for (size_t i = 0; i < src.size(); ++i) src[i] = uint16_t(1 + i % 65535);
            for (size_t i = 0; i < bias.size(); ++i) bias[i] = uint16_t(0x8000 + i);
            CHECK(!pack_bias_gemm_weights(l, nullptr, bias.data(), packed, why));
            CHECK(pack_bias_gemm_weights(l, src.data(), bias.data(), packed, why));
            CHECK(packed.size() * 2 == l.b_bytes());
            size_t count = 0;
            // Independent traversal by column group, N tile, K tile, final bias tail.
            for (size_t g = 0; g < cols; ++g)
                for (size_t j = g * 64; j < n; j += cols * 64)
                    for (size_t t = 0; t < l.padded_k(); t += 64)
                        for (size_t a = 0; a <= 64; ++a)
                            for (size_t b = j; b < j + 64; ++b) {
                                uint16_t expected = 0;
                                if (b < bias.size()) {
                                    if (a == 64 && t + 64 == l.padded_k()) expected = bias[b];
                                    if (a < 64 && t + a < k) expected = src[b*k + t + a];
                                }
                                CHECK(packed[count++] == expected);
                            }
            CHECK(count == packed.size());
            for (auto m : kBiasRows) {
                const hm::audio::xdna2::bias::Layout shape{cols, m, k, n};
                auto rows = m - 1;
                std::vector<uint16_t> x(rows * k, 0x3f81), a, c(shape.c_bytes()/2), y(rows * bias.size());
                CHECK(pack_bias_gemm_activation(shape, x.data(), rows, a, why) && a.size()*2 == shape.a_bytes());
                CHECK(std::count(a.begin(), a.end(), 0x3f81) == int64_t(x.size()));
                CHECK(!a[shape.a(rows, k-1)]);
                for (size_t i = 0; i < rows; ++i)
                    for (size_t j = 0; j < bias.size(); ++j)
                        c[shape.c(i, j)] = uint16_t(i * 19 + j);
                CHECK(unpack_bias_gemm_output(shape, c.data(), rows, y, why) && y.size() == rows * bias.size());
                for (size_t i = 0; i < y.size(); ++i)
                    CHECK(y[i] == uint16_t(i / bias.size() * 19 + i % bias.size()));
                CHECK(!pack_bias_gemm_activation(shape, x.data(), m+1, a, why) &&
                      !unpack_bias_gemm_output(shape, c.data(), m+1, y, why));
            }
        }
    }
    CHECK(argc <= 2);
    if (argc == 2) {
        BiasPackage pkg;
        std::string err;
        for (unsigned cols : {1, 2}) {
            if (!load_bias_package(argv[1], cols, pkg, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            CHECK(pkg.cols == cols && pkg.shapes.size() == 48);
        }
    }
}
