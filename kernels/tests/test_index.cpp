#include "bench_check.hpp"
#include "oracle.hpp"
#include "index_slots.hpp"
#include "../hip/selection.hpp"
#include <random>

// Replay four byte passes and the position-ordered tile scatter. The oracle
// uses stable sorting and does not share the float transform or cutoff logic.
static vector<int> select_keys(const vector<unsigned> &keys, unsigned limit) {
    unsigned prefix = 0, rank = limit;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        unsigned bins[256]{};
        for (unsigned key : keys)
            if (hm::matches(key, prefix, shift)) ++bins[(key >> shift) & 255];
        unsigned above = 0;
        for (int b = 255; b >= 0; --b) {
            if (above + bins[b] >= rank) {
                auto next = hm::select_bin(prefix | (unsigned(b) << shift), rank - above, bins[b]);
                prefix = next.key;
                rank = next.rank;
                break;
            }
            above += bins[b];
            if (!b) prefix = rank = 0;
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

static void whole_bins() {
    std::mt19937 rng(1151);
    unsigned cases = 0;
    for (unsigned n : {0, 1, 7, 8, 9, 31, 32, 33, 511, 512, 513, 1023, 1024, 2047, 2048,
                       2049, 4096, 4097, 16383, 16384, 16385, 65539, 131072, 131073})
        for (unsigned limit : {HM_TOP_TOKENS, HM_TOP_BLOCKS})
            for (unsigned mode = 0; mode < 12; ++mode) {
                vector<unsigned> keys(n);
                for (unsigned i = 0; i < n; ++i) {
                    unsigned x = rng();
                    switch (mode) {
                    case 0: break;
                    case 1: keys[i] = hm::score_key(i % 2 ? -0.f : 0.f); break;
                    case 2: keys[i] = x % 7; break;
                    case 3: keys[i] = i < limit ? 0xff000000 | (x & 255) : 0xfeffffff; break;
                    case 4: keys[i] = i < limit + 1 ? 0x88000001 : 0x88000000; break;
                    case 5: keys[i] = 0x7fff0000 | (x & 65535); break;
                    case 6: keys[i] = i < limit ? (x & 65535) + 1 : 0; break;
                    case 7: keys[i] = i + 1 == n ? UINT32_MAX : (x & 255); break;
                    case 8: keys[i] = x; break;
                    case 9: keys[i] = i % 5 ? hm::score_key(-INFINITY) : x; break;
                    case 10: keys[i] = i < limit ? 1 : 0; break;
                    case 11: keys[i] = 0x80000000u + (i % 2); break;
                    }
                }
                vector<int> want;
                for (unsigned i = 0; i < n; ++i)
                    if (keys[i]) want.push_back(i);
                std::stable_sort(want.begin(), want.end(), [&](int i, int j) { return keys[i] > keys[j]; });
                if (want.size() > limit) want.resize(limit);
                std::sort(want.begin(), want.end());
                if (select_keys(keys, limit) != want) fail("whole-bin cutoff or tie rank");
                ++cases;
            }
    if (cases != 576) fail("incomplete cutoff coverage");
    auto all = hm::select_bin(0, 7, 7), full = hm::select_bin(0x81000000, 7, 7);
    if (all.key || all.rank || full.key != 0x80ffffff || full.rank)
        fail("whole bin did not end refinement");
    std::printf("%u stable whole-bin cases passed\n", cases);
}

static void independent_slots(unsigned m, unsigned source) {
    IndexSlots f(m, source);
    hm_kv_pages p{f.pool.data(), f.table.data(), f.stride, f.pages, source};
    for (unsigned r = 0; r < m; ++r) {
        const float *row = f.scores.data() + r * f.n;
        for (unsigned i = 0; i < f.n; ++i) {
            hm::PageRow addr;
            if (!hm::locate(p, r, i, addr)) fail("missing slot page");
            if (i >= f.lengths[r]) {
                if (row[i] != -INFINITY) fail("unreachable slot score");
            } else if (!(i % 61) || i + 1 == f.lengths[r]) {
                float score = ref::index(f.q.data() + r * 32 * HM_KEY_BYTES,
                                         f.pool.data() + addr.key, f.weights.data() + r * 32);
                Errors{}.compare(score, row[i]);
            }
        }
        vector<unsigned> keys;
        for (unsigned i = 0; i < f.width; ++i) {
            keys.push_back(hm::block_key(row, i, f.lengths[r]));
            if (keys.back() != f.peaks[r * f.width + i]) fail("cross-slot maximum");
        }
        auto selected = select_keys(keys, HM_TOP_BLOCKS);
        if (!std::equal(selected.begin(), selected.end(), f.blocks.begin() + r * HM_TOP_BLOCKS))
            fail("cross-slot block selection");
        auto best = tokens(vector<float>(row, row + f.n));
        if (!std::equal(best.begin(), best.end(), f.tokens.begin() + r * HM_TOP_TOKENS))
            fail("cross-slot token selection");
    }
}

int main() {
    for (unsigned m : {1, 32, 64, 256})
        for (unsigned src : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
            independent_slots(m, src);
    whole_bins();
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
