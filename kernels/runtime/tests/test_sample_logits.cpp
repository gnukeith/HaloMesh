#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>

using namespace hmrt;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (0)

// Full stable sort, then sample the truncated cumulative weights in rank order.
static void check_draws(const std::vector<float> &row, float temperature, uint32_t k, float p) {
    std::vector<uint32_t> ids(row.size());
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return row[a] > row[b]; });
    if (k && k < ids.size()) ids.resize(k);
    double scale = 1.0 / std::max(temperature, 1e-5f);
    std::vector<double> cdf;
    double sum = 0;
    for (auto id : ids) {
        sum += std::exp(row[id] * scale - row[ids.front()] * scale);
        cdf.push_back(sum);
    }
    if (p > 0.f && p < 1.f)
        cdf.erase(std::lower_bound(cdf.begin(), cdf.end(), p * sum) + 1, cdf.end());

    Rng actual(7351), expected(7351);
    for (int i = 0; i < 32; ++i) {
        double u = expected.uniform01() * cdf.back();
        auto at = std::upper_bound(cdf.begin(), cdf.end(), u);
        CHECK(at != cdf.end());
        uint32_t tie = UINT32_MAX;
        auto token = sample_logits(row.data(), int(row.size()), temperature, k, p, actual, &tie);
        CHECK(token == ids[at - cdf.begin()]);
        CHECK(tie == token && actual.state == expected.state);
    }
}

int main() {
    // Equal scores are ordered by token ID, including ties at both cutoffs.
    float ties[128] = {-1.f, 0.f, -0.f};
    Rng actual(42), expected(42);
    for (int i = 0; i < 128; ++i) {
        uint32_t tie = 99;
        uint32_t token = sample_logits(ties, 128, 1.f, 4, .5f, actual, &tie);
        CHECK(token == (expected.uniform01() < .5 ? 1u : 2u));
        CHECK(tie == token && actual.state == expected.state);
    }

    uint32_t tie = 99;
    CHECK(sample_logits(nullptr, 0, 1.f, 4, .5f, actual, &tie) == 0 && tie == 99);
    CHECK(sample_logits(nullptr, -3, 1.f, 4, .5f, actual, &tie) == 0 && tie == 99);
    CHECK(sample_logits(ties, 128, 0.f, 4, .5f, actual, &tie) == 1 && tie == 1);
    tie = 99;
    CHECK(sample_logits(ties, 128, std::numeric_limits<float>::quiet_NaN(), 4, .5f, actual, &tie) == 1 &&
          tie == 1);
    CHECK(actual.state == expected.state);

    {
        Rng a(42), e(42);
        uint32_t expected_token = e.uniform01() < .5 ? 1u : 2u;
        CHECK(sample_logits(ties, 128, 1.f, 4, .5f, a) == expected_token && a.state == e.state);
    }
    {
        // The smallest positive float still outranks zero at maximum temperature.
        Rng a(777), e(777);
        float scores[2] = {0.f, std::numeric_limits<float>::denorm_min()};
        uint32_t t = 99;
        CHECK(sample_logits(scores, 2, std::numeric_limits<float>::max(), 1, 1.f, a, &t) == 1);
        CHECK(t == 1);
        e.uniform01();
        CHECK(a.state == e.state);
    }
    {
        // Infinite temperature maps finite scores to zero; ties follow ID order.
        Rng a(43), e(43);
        float scores[3] = {5.f, -1.f, 0.f};
        uint32_t t = 99;
        uint32_t token = sample_logits(scores, 3, INFINITY, 3, .95f, a, &t);
        double u = e.uniform01() * 3.0;
        uint32_t want = u < 1.0 ? 0u : (u < 2.0 ? 1u : 2u);
        CHECK(token == want && t == want && a.state == e.state);
    }
    {
        // An infinite score leaves the legacy fallback without advancing RNG.
        Rng a(9), e(9);
        float scores[3] = {INFINITY, 0.f, 1.f};
        uint32_t t = 99;
        CHECK(sample_logits(scores, 3, 1.f, 1, 1.f, a, &t) == 0 && t == 0);
        CHECK(a.state == e.state);
    }
    check_draws({0.f, 1.f, 1.f}, .75f, 2, .95f);

    std::vector<float> row(1025, -1.f);
    row[7] = 0.f;
    row[99] = 1e-6f;
    row[990] = 2e-6f;
    check_draws(row, 1e-8f, 3, 1.f);
    row.back() = INFINITY;
    CHECK(sample_logits(row.data(), 1025, 1.f, 1, 1.f, actual, &tie) == 1024);
    CHECK(tie == 1024 && actual.state == expected.state);

    Rng gen(123);
    for (auto &x : row) x = float(gen.next() % 64) / 8.f;
    for (uint32_t k : {1u, 2u, 40u, 64u, 65u, 0u, 1025u, 1026u}) {
        check_draws(row, .75f, k, .95f);
        check_draws(row, 1.f, k, 1.f);
    }
    row[997] = row[473] = row[305] = 32.f;
    check_draws(row, 1.f, 40, .95f);
    row.back() = -INFINITY;
    check_draws(row, 1.f, 40, .95f);
    std::iota(row.begin(), row.end(), 0.f);
    check_draws(row, 2.f, 64, .95f);

    std::vector<float> flat(1025, -0.f);
    flat.back() = 0.f;
    check_draws(flat, 1.f, 64, .95f);

    std::vector<float> huge(65, 3e38f);
    check_draws(huge, 1.f, 2, .95f);
}
