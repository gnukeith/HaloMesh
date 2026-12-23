#include "bench_check.hpp"
#include "oracle.hpp"
#include "../hip/selection.hpp"
#include <random>

// Replay four byte passes and the position-ordered tile scatter. The oracle
// uses stable sorting and does not share the float transform or cutoff logic.
static vector<int> select_keys(const vector<unsigned> &keys, unsigned limit) {
    unsigned prefix = 0, rank = limit;
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned bins[256]{};
        for (unsigned key : keys)
            if (hm::matches(key, prefix, shift)) ++bins[(key >> shift) & 255];
        unsigned above = 0;
        for (int b = 255; b >= 0; --b) {
            if (above + bins[b] >= rank) {
                prefix |= unsigned(b) << shift;
                rank -= above;
                break;
            }
            above += bins[b];
        }
        if (above >= limit) fail("invalid rank");
    }
    vector<int> out;
    unsigned ties = 0;
    for (unsigned start = 0; start < keys.size(); start += hm::tile) {
        for (unsigned i = start; i < std::min<unsigned>(start + hm::tile, keys.size()); ++i) {
            unsigned k = keys[i];
            if (k > prefix || (k && k == prefix && ties++ < rank)) out.push_back(i);
        }
    }
    return out;
}

static vector<int> tokens(const vector<float> &x) {
    vector<unsigned> keys;
    for (auto v : x) keys.push_back(hm::score_key(v));
    auto result = select_keys(keys, 512);
    if (result != ref::best(x, 512)) fail("token ties or order");
    return result;
}

static void rescore() {
    constexpr unsigned n = 32771;
    vector<uint8_t> q(32 * 68), keys(n * 68);
    vector<float> weights(32), first(n), dense(n, -INFINITY);
    for (unsigned h = 0; h < 32; ++h) {
        weights[h] = (h % 3 ? 1.f : -1.f) / 32;
        q[h * 68 + h] = 2;
        std::fill_n(&q[h * 68 + 64], 4, 127);
    }
    for (unsigned i = 0; i < n; ++i) {
        auto *key = &keys[i * 68];
        for (unsigned h = 0; h < 32; ++h) key[h] = (i * (h + 1) + i / 23) % 16;
        std::fill_n(key + 64, 4, 127);
        first[i] = ref::index(q.data(), key, weights.data());
    }
    auto mask = ref::blocks(first, n);
    vector<unsigned> ids;
    for (unsigned i = 0; i < mask.size(); ++i)
        if (mask[i]) ids.push_back(i);
    if (ids.size() != 2048) fail("candidate list length");
    std::reverse(weights.begin(), weights.end());
    for (unsigned i = 0; i < n; ++i)
        if (mask[i / 8]) dense[i] = ref::index(q.data(), &keys[i * 68], weights.data());
    vector<float> compact(hm::score_width(n, true), -INFINITY);
    for (unsigned i = 0; i < compact.size(); ++i) {
        unsigned pos = hm::position(ids.data(), i);
        if (pos < n) compact[i] = ref::index(q.data(), &keys[pos * 68], weights.data());
    }
    auto picked = tokens(compact);
    for (int &i : picked) i = hm::position(ids.data(), i);
    if (picked != ref::best(dense, 512)) fail("candidate rescore mismatch");
}

int main() {
    rescore();
    if (hm::score_key(-0.f) != hm::score_key(0.f) || hm::score_key(-INFINITY) ||
        hm::score_key(NAN) != UINT32_MAX || hm::score_key(INFINITY) != UINT32_MAX)
        fail("invalid score coding");
    std::mt19937 rng(1151);
    for (unsigned n : {0u, 1u, 127u, 128u, 129u, 65535u, 65536u, 262144u, 524288u, 1048576u}) {
        vector<float> x(n, -INFINITY);
        for (unsigned i = 0; i < n; ++i)
            if (i % 4 == 0) x[i] = i % 8 ? -0.f : 0.f;
        if (n) x.back() = -100;
        tokens(x);
        for (float &v : x) v = float(int(rng() % 2048) - 1024) / 32.f;
        tokens(x);
        vector<unsigned> maxima, blocks(2048, UINT32_MAX);
        for (unsigned i = 0; i < n; i += 8) {
            float v = *std::max_element(x.begin() + i, x.begin() + std::min(n, i + 8));
            maxima.push_back(i + 8 >= n ? UINT32_MAX : hm::score_key(v));
        }
        auto keep = select_keys(maxima, 2048);
        if (keep.size() > blocks.size()) fail("too many blocks");
        std::copy(keep.begin(), keep.end(), blocks.begin());
        auto mask = ref::blocks(x, n);
        if (std::count(mask.begin(), mask.end(), 1) != int(keep.size())) fail("block count");
        for (int b : keep)
            if (!mask[b]) fail("block selection");
        if (n && keep.back() != int((n - 1) / 8)) fail("missing newest block");
        vector<float> compact, masked(n, -INFINITY);
        vector<unsigned> ids;
        for (unsigned i = 0; i < hm::score_width(n, true); ++i) {
            unsigned pos = hm::position(blocks.data(), i);
            if (pos >= n) continue;
            ids.push_back(pos);
            compact.push_back(masked[pos] = -x[pos]);
        }
        if (n >= 262144 && compact.size() != 16384) fail("compact budget");
        auto local = tokens(compact);
        for (int &i : local) i = ids[i];
        if (local != ref::best(masked, 512)) fail("compact absolute positions");
    }
}
