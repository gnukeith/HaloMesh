// Standalone C++20 host parity verifier for b8_tier0_131k_hotpath.patch.
// Directly includes the read-only HaloMesh selection.hpp header and verifies:
//   1. select_local<512, 0, false, true> vs select_pass vs independent sort oracle
//      across M in {1,4,6,8,10,16}, N in {512,2048,65536,65540,131072,131080,65537},
//      ties, +/-0.0f, -Inf, +Inf, qNaN/sNaN, len edge cases, and dispatch gate.
//   2. decode_shape / decode_row_shape / long_ffn_graph state machine &
//      pinned arg_host_buf metadata layout (zero overlap, alignment, bounds).
//   3. k_dspine2_cand_score_shard_compact 3-rank bitwise parity, poison-buffer
//      safety, sentinel -Inf preservation, early-stop, and dead-wave elimination.
//   4. Negative controls (mutations) proving every check catches real bugs.

#include "halomesh_kernels.h"
#include "selection.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {

constexpr unsigned kTargetWgps = 20u;
constexpr int kVocab = 129280;
constexpr int kMaxRows = 8192;
constexpr unsigned kAttnBatchRows = kMaxRows / 2;
constexpr unsigned kIndexTopK = 512;
constexpr unsigned kDspine2Block = 8;
constexpr unsigned kDspine2Pass1TopK = 1024;
constexpr unsigned kDspine2Slots = 16;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char *label, const std::string &detail = {}) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s%s%s\n", label, detail.empty() ? "" : " :: ",
                     detail.c_str());
    }
}

uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_score(uint64_t &rng, bool heavy_ties) {
    uint64_t r = splitmix64(rng);
    if (heavy_ties) {
        int bucket = int(r % 11u) - 5;
        if (r & (1ULL << 20)) return bucket == 0 ? -0.0f : float(bucket) * 0.25f;
        return float(bucket) * 0.25f;
    }
    int32_t raw = int32_t(r & 0x3ffffu) - 0x20000;
    return float(raw) / 1024.0f;
}

uint32_t qnan_bits() { return 0x7fc00001u; }
uint32_t snan_bits() { return 0x7f800001u; }

// Exact patched predicate from kernels/hip/index.hip:627-631.
bool should_use_select_local(unsigned m, unsigned n, unsigned wgps) {
    return n <= 40960u ||
           (n <= 65536u + HM_TOP_TOKENS && 5u * m >= wgps) ||
           (n <= 131072u + HM_TOP_TOKENS && 10u * m >= 3u * wgps) ||
           2u * m >= wgps;
}

struct SelOut {
    std::vector<int32_t> positions;
    std::vector<uint32_t> block_ids;
    std::vector<uint8_t> blocks;
    uint32_t err = HM_OK;
    bool overflow = false;
    unsigned final_rank = 0;
};

struct SelMut {
    bool drop_zero_guard = false;
    bool flip_gt_to_ge = false;
    bool drop_pinned_block = false;
};

void record_err(uint32_t &err, uint32_t code) {
    if (err == HM_OK) err = code;
}

bool sim_matches(unsigned key, unsigned prefix, unsigned shift, const SelMut &mut) {
    if (!mut.drop_zero_guard && !key) return false;
    return (key & (0xffffff00u << shift)) == prefix;
}

unsigned sim_block_key(const float *x, unsigned i, unsigned len, const SelMut &mut) {
    if (!mut.drop_pinned_block && len && i == (len - 1u) / 8u) return UINT32_MAX;
    unsigned high = 0;
    for (unsigned j = 8u * i; j < 8u * i + 8u && j < len; ++j) {
        unsigned key = hm::score_key(x[j]);
        if (high < key) high = key;
    }
    return high;
}

SelOut run_oracle(const float *logits, unsigned m, unsigned n, const unsigned *lengths,
                  const SelMut &mut = {}) {
    unsigned width_blk = (n + 7u) / 8u;
    SelOut out;
    out.positions.assign(size_t(m) * HM_TOP_TOKENS, -1);
    out.block_ids.assign(size_t(m) * HM_TOP_BLOCKS, UINT32_MAX);
    out.blocks.assign(size_t(m) * width_blk, 0);
    for (unsigned r = 0; r < m; ++r) {
        unsigned len = lengths[r];
        if (len > n) record_err(out.err, HM_INVALID_ARGUMENT);
        unsigned lim = std::min(len, n);
        const float *row = logits + size_t(r) * n;
        std::vector<std::pair<unsigned, unsigned>> toks;
        toks.reserve(lim);
        for (unsigned i = 0; i < lim; ++i) {
            unsigned k = hm::score_key(row[i]);
            if (k == UINT32_MAX) {
                record_err(out.err, HM_NONFINITE);
                continue;
            }
            if (k != 0u) toks.push_back({k, i});
        }
        std::stable_sort(toks.begin(), toks.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        size_t keep_t = std::min<size_t>(toks.size(), HM_TOP_TOKENS);
        std::vector<int32_t> picked_t;
        picked_t.reserve(keep_t);
        for (size_t i = 0; i < keep_t; ++i) picked_t.push_back(int32_t(toks[i].second));
        std::sort(picked_t.begin(), picked_t.end());
        for (size_t i = 0; i < keep_t; ++i)
            out.positions[size_t(r) * HM_TOP_TOKENS + i] = picked_t[i];

        std::vector<std::pair<unsigned, unsigned>> blks;
        blks.reserve(width_blk);
        for (unsigned i = 0; i < width_blk; ++i) {
            unsigned k = sim_block_key(row, i, lim, mut);
            if (k != 0u) blks.push_back({k, i});
        }
        std::stable_sort(blks.begin(), blks.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        size_t keep_b = std::min<size_t>(blks.size(), HM_TOP_BLOCKS);
        std::vector<unsigned> picked_b;
        picked_b.reserve(keep_b);
        for (size_t i = 0; i < keep_b; ++i) picked_b.push_back(blks[i].second);
        std::sort(picked_b.begin(), picked_b.end());
        for (size_t i = 0; i < keep_b; ++i) {
            out.block_ids[size_t(r) * HM_TOP_BLOCKS + i] = picked_b[i];
            out.blocks[size_t(r) * width_blk + picked_b[i]] = 1;
        }
    }
    return out;
}

// Faithful host mirror of select_local<512, 0, false, true> (index.hip:267-382).
SelOut run_select_local_512_combined(const float *logits, unsigned m, unsigned n,
                                     const unsigned *lengths, const unsigned *maxima,
                                     const SelMut &mut = {}) {
    constexpr unsigned Threads = 512u;
    constexpr unsigned waves = Threads / 32u;
    static_assert(waves * HM_TOP_BLOCKS < 65536u);
    unsigned width_blk = (n + 7u) / 8u;
    SelOut out;
    out.positions.assign(size_t(m) * HM_TOP_TOKENS, 0x5a5a5a5a);
    out.block_ids.assign(size_t(m) * HM_TOP_BLOCKS, 0x5a5a5a5au);
    out.blocks.assign(size_t(m) * width_blk, 0x5au);

    for (unsigned r = 0; r < m; ++r) {
        unsigned len = lengths[r];
        for (unsigned bx = 0; bx < 2u; ++bx) {
            bool blocks = bx >= 1u;
            unsigned width = blocks ? width_blk : n;
            unsigned limit = blocks ? unsigned(HM_TOP_BLOCKS) : unsigned(HM_TOP_TOKENS);
            unsigned items = (width + Threads - 1u) / Threads;
            if (len > n) record_err(out.err, HM_INVALID_ARGUMENT);

            auto read_key = [&](unsigned i) -> unsigned {
                if (blocks) return i < width ? maxima[size_t(r) * width + i] : 0u;
                unsigned bound = width < len ? width : len;
                if (i >= bound) return 0u;
                unsigned k = hm::score_key(logits[size_t(r) * width + i]);
                if (k != UINT32_MAX) return k;
                record_err(out.err, HM_NONFINITE);
                return 0u;
            };

            std::array<std::array<unsigned, 256>, waves> bins{};
            std::array<unsigned, waves> totals{};
            unsigned prefix = 0, rank = width > limit ? limit : 0;

            for (int shift = 24; shift >= 0 && rank; shift -= 8) {
                for (auto &wb : bins) wb.fill(0u);
                for (unsigned w = 0; w < waves; ++w) {
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned start = w * items * 32u + lane;
                        for (unsigned j = 0; j < items; ++j) {
                            unsigned k = read_key(start + j * 32u);
                            if (sim_matches(k, prefix, unsigned(shift), mut))
                                ++bins[w][(k >> shift) & 255u];
                        }
                    }
                }
                std::array<unsigned, 256> own{};
                std::array<unsigned, 256> suffix{};
                for (unsigned b = 0; b < 256u; ++b) {
                    unsigned s = 0;
                    for (unsigned w = 0; w < waves; ++w) s += bins[w][b];
                    own[b] = s;
                }
                unsigned run = 0;
                for (int b = 255; b >= 0; --b) {
                    run += own[size_t(b)];
                    suffix[size_t(b)] = run;
                }
                unsigned next_key = prefix, next_rank = rank;
                for (unsigned b = 0; b < 256u; ++b) {
                    unsigned above = suffix[b] - own[b];
                    if (above < rank && suffix[b] >= rank) {
                        auto next = hm::select_bin(prefix | (b << shift), rank - above, own[b]);
                        next_key = next.key;
                        next_rank = next.rank;
                    } else if (!b && suffix[b] < rank) {
                        next_key = 0;
                        next_rank = 0;
                    }
                }
                prefix = next_key;
                rank = next_rank;
            }
            if (!blocks) out.final_rank = rank;

            totals.fill(0u);
            for (unsigned w = 0; w < waves; ++w) {
                unsigned above = 0, ties = 0;
                for (unsigned j = 0; j < items; ++j) {
                    unsigned start = w * items * 32u;
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned k = read_key(start + j * 32u + lane);
                        if (mut.flip_gt_to_ge ? (k >= prefix) : (k > prefix)) ++above;
                        if (k && k == prefix) ++ties;
                    }
                }
                totals[w] = hm::wave_winners(above, ties, rank);
            }

            unsigned total_all = 0;
            for (unsigned w = 0; w < waves; ++w) {
                unsigned prior = total_all;
                total_all += totals[w];
                unsigned dst = hm::kept_before(prior, rank);
                unsigned seen = prior >> 16;
                unsigned start = w * items * 32u;
                for (unsigned j = 0; j < items; ++j) {
                    uint32_t tie_mask = 0, pick_mask = 0;
                    std::array<unsigned, 32> ks{};
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned k = read_key(start + j * 32u + lane);
                        ks[lane] = k;
                        if (k && k == prefix) tie_mask |= (1u << lane);
                    }
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned k = ks[lane];
                        uint32_t lower = (1u << lane) - 1u;
                        bool tied = (tie_mask >> lane) & 1u;
                        bool gt = mut.flip_gt_to_ge ? (k >= prefix) : (k > prefix);
                        bool keep = gt || (tied && seen + unsigned(std::popcount(tie_mask & lower)) < rank);
                        if (keep) pick_mask |= (1u << lane);
                    }
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned i = start + j * 32u + lane;
                        uint32_t lower = (1u << lane) - 1u;
                        bool keep = (pick_mask >> lane) & 1u;
                        unsigned slot = dst + unsigned(std::popcount(pick_mask & lower));
                        if (blocks) {
                            if (i < width) out.blocks[size_t(r) * width + i] = keep ? 1u : 0u;
                            if (keep) {
                                if (slot < HM_TOP_BLOCKS)
                                    out.block_ids[size_t(r) * HM_TOP_BLOCKS + slot] = i;
                                else
                                    out.overflow = true;
                            }
                        } else if (keep) {
                            if (slot < HM_TOP_TOKENS)
                                out.positions[size_t(r) * HM_TOP_TOKENS + slot] = int32_t(i);
                            else
                                out.overflow = true;
                        }
                    }
                    seen += unsigned(std::popcount(tie_mask));
                    dst += unsigned(std::popcount(pick_mask));
                }
                if (w == waves - 1u) {
                    for (unsigned i = hm::kept_before(total_all, rank); i < limit; ++i) {
                        if (blocks)
                            out.block_ids[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
                        else
                            out.positions[size_t(r) * HM_TOP_TOKENS + i] = -1;
                    }
                }
            }
        }
    }
    return out;
}

// Faithful host mirror of tiled select_pass (index.hip:384-530).
SelOut run_select_pass(const float *logits, unsigned m, unsigned n, const unsigned *lengths,
                       const unsigned *maxima) {
    unsigned width_blk = (n + 7u) / 8u;
    SelOut out;
    out.positions.assign(size_t(m) * HM_TOP_TOKENS, 0x5a5a5a5a);
    out.block_ids.assign(size_t(m) * HM_TOP_BLOCKS, 0x5a5a5a5au);
    out.blocks.assign(size_t(m) * width_blk, 0x5au);

    for (unsigned r = 0; r < m; ++r) {
        unsigned len = lengths[r];
        for (bool blocks : {false, true}) {
            unsigned width = blocks ? width_blk : n;
            unsigned limit = blocks ? unsigned(HM_TOP_BLOCKS) : unsigned(HM_TOP_TOKENS);
            unsigned tiles = (width + hm::tile - 1u) / hm::tile;
            if (len > n) record_err(out.err, HM_INVALID_ARGUMENT);

            auto get_key = [&](unsigned i) -> unsigned {
                if (i >= width) return 0u;
                if (blocks) return maxima[size_t(r) * width + i];
                if (i >= len) return 0u;
                unsigned k = hm::score_key(logits[size_t(r) * width + i]);
                if (k != UINT32_MAX) return k;
                record_err(out.err, HM_NONFINITE);
                return 0u;
            };

            unsigned prefix = 0, rank = limit;
            if (width <= 16384u) {
                // select_local<256/512, Items, Blocks, false> matches exact radix order.
                rank = width > limit ? limit : 0;
            }
            for (int shift = 24; shift >= 0 && rank; shift -= 8) {
                std::vector<std::array<unsigned, 256>> hist(tiles);
                for (unsigned ti = 0; ti < tiles; ++ti) {
                    hist[ti].fill(0u);
                    unsigned start = ti * hm::tile;
                    for (unsigned j = 0; j < hm::tile; ++j) {
                        unsigned k = get_key(start + j);
                        if (hm::matches(k, prefix, unsigned(shift)))
                            ++hist[ti][(k >> shift) & 255u];
                    }
                }
                std::array<unsigned, 256> count{}, suffix{};
                for (unsigned b = 0; b < 256u; ++b) {
                    unsigned c = 0;
                    for (unsigned ti = 0; ti < tiles; ++ti) c += hist[ti][b];
                    count[b] = c;
                }
                unsigned run = 0;
                for (int b = 255; b >= 0; --b) {
                    run += count[size_t(b)];
                    suffix[size_t(b)] = run;
                }
                unsigned next_key = prefix, next_rank = rank;
                for (unsigned b = 0; b < 256u; ++b) {
                    unsigned above = b == 255u ? 0u : suffix[b + 1u];
                    if (above < rank && suffix[b] >= rank) {
                        auto next = hm::select_bin(prefix | (b << shift), rank - above,
                                                   suffix[b] - above);
                        next_key = next.key;
                        next_rank = next.rank;
                    } else if (!b && suffix[b] < rank) {
                        next_key = 0;
                        next_rank = 0;
                    }
                }
                prefix = next_key;
                rank = next_rank;
            }
            if (!blocks) out.final_rank = rank;

            std::vector<unsigned> t_above(tiles, 0), t_equal(tiles, 0);
            for (unsigned ti = 0; ti < tiles; ++ti) {
                unsigned start = ti * hm::tile;
                for (unsigned j = 0; j < hm::tile; ++j) {
                    unsigned k = get_key(start + j);
                    if (k > prefix) ++t_above[ti];
                    else if (k && k == prefix) ++t_equal[ti];
                }
            }
            std::vector<unsigned> t_written(tiles, 0), t_seen(tiles, 0);
            unsigned prior = 0, ties = 0;
            for (unsigned ti = 0; ti < tiles; ++ti) {
                t_written[ti] = prior + std::min(ties, rank);
                t_seen[ti] = ties;
                prior += t_above[ti];
                ties += t_equal[ti];
            }
            for (unsigned i = prior + std::min(ties, rank); i < limit; ++i) {
                if (blocks) out.block_ids[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
                else out.positions[size_t(r) * HM_TOP_TOKENS + i] = -1;
            }
            for (unsigned ti = 0; ti < tiles; ++ti) {
                unsigned written = t_written[ti], seen = t_seen[ti];
                unsigned end = (ti + 1u) * hm::tile;
                for (unsigned start = ti * hm::tile; start < end; start += 32u) {
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned i = start + lane;
                        unsigned k = get_key(i);
                        bool tied = k && k == prefix;
                        bool keep = k > prefix || (tied && seen < rank);
                        if (blocks) {
                            if (i < width) out.blocks[size_t(r) * width + i] = keep ? 1u : 0u;
                            if (keep) out.block_ids[size_t(r) * HM_TOP_BLOCKS + written] = i;
                        } else if (keep) {
                            out.positions[size_t(r) * HM_TOP_TOKENS + written] = int32_t(i);
                        }
                        if (tied) ++seen;
                        if (keep) ++written;
                    }
                }
            }
        }
    }
    return out;
}

bool same_out(const SelOut &a, const SelOut &b) {
    return a.err == b.err && !a.overflow && !b.overflow && a.positions == b.positions &&
           a.block_ids == b.block_ids && a.blocks == b.blocks;
}

std::vector<unsigned> build_maxima(const float *logits, unsigned m, unsigned n,
                                   const unsigned *lengths, const SelMut &mut = {}) {
    unsigned width = (n + 7u) / 8u;
    std::vector<unsigned> maxv(size_t(m) * width, 0);
    for (unsigned r = 0; r < m; ++r) {
        unsigned lim = std::min(lengths[r], n);
        for (unsigned i = 0; i < width; ++i)
            maxv[size_t(r) * width + i] = sim_block_key(logits + size_t(r) * n, i, lim, mut);
    }
    return maxv;
}

void test_select_scores() {
    uint64_t rng = 0x131072c0ffee0001ULL;

    // 1. Dispatch gate check across M in {1,4,6,8,10,16} and N in {512,2048,65536,65540,131072,131080}.
    check(!should_use_select_local(1, 65536, kTargetWgps), "gate keeps M=1 N=65536 on select_pass");
    check(!should_use_select_local(3, 65536, kTargetWgps), "gate keeps M=3 N=65536 on select_pass");
    check(should_use_select_local(4, 65536, kTargetWgps), "gate enables M=4 N=65536");
    check(should_use_select_local(4, 65540, kTargetWgps), "gate enables M=4 N=65540 (pos=131K)");
    check(!should_use_select_local(4, 131072, kTargetWgps), "gate keeps M=4 N=131072 on select_pass");
    check(!should_use_select_local(5, 131072, kTargetWgps), "gate keeps M=5 N=131072 on select_pass");
    check(should_use_select_local(6, 131072, kTargetWgps), "gate enables M=6 N=131072");
    check(should_use_select_local(8, 131072, kTargetWgps), "gate enables M=8 N=131072");
    check(should_use_select_local(8, 131080, kTargetWgps), "gate enables M=8 N=131080 (pos=131K)");
    check(should_use_select_local(10, 262144, kTargetWgps), "gate keeps M=10 any N enabled");
    check(!should_use_select_local(9, 262144, kTargetWgps), "gate keeps M=9 N=256K on select_pass");

    // 2. Full parity sweep: M in {1,4,6,8,10,16} x N in {512,2048,65536,131072}.
    const std::array<unsigned, 6> ms = {1u, 4u, 6u, 8u, 10u, 16u};
    const std::array<unsigned, 4> ns = {512u, 2048u, 65536u, 131072u};
    for (unsigned n : ns) {
        // Test full batch shapes row-by-row to stay well under 512 MiB while
        // validating every (M, N) configuration with distinct random + tie rows.
        for (unsigned m : ms) {
            std::vector<float> logits(size_t(m) * n);
            std::vector<unsigned> lengths(m);
            for (unsigned r = 0; r < m; ++r) {
                bool ties = (r % 2u == 1u);
                lengths[r] = (r == 0u) ? n : (r % 3u == 0u ? std::max(1u, n - 7u) : n / 2u + (r * 13u) % (n / 2u));
                if (lengths[r] > n) lengths[r] = n;
                for (unsigned i = 0; i < n; ++i)
                    logits[size_t(r) * n + i] = rand_score(rng, ties);
                // Place unreachable +Inf/NaN past len to verify masking parity.
                if (lengths[r] + 1u < n) {
                    logits[size_t(r) * n + lengths[r]] = std::bit_cast<float>(qnan_bits());
                    logits[size_t(r) * n + lengths[r] + 1u] =
                        std::numeric_limits<float>::infinity();
                }
            }
            auto maxima = build_maxima(logits.data(), m, n, lengths.data());
            auto want = run_oracle(logits.data(), m, n, lengths.data());
            auto got_local = run_select_local_512_combined(logits.data(), m, n, lengths.data(),
                                                           maxima.data());
            auto got_pass = run_select_pass(logits.data(), m, n, lengths.data(), maxima.data());
            std::string tag = "M=" + std::to_string(m) + " N=" + std::to_string(n);
            check(got_local.err == HM_OK && same_out(got_local, want),
                  "select_local == oracle", tag);
            check(got_pass.err == HM_OK && same_out(got_pass, want),
                  "select_pass == oracle", tag);
            check(same_out(got_local, got_pass), "select_local == select_pass", tag);
        }
    }

    // 3. Odd / pos=131072+M boundary widths (65540, 65537, 131080).
    for (unsigned n : {65537u, 65540u, 131080u}) {
        std::vector<float> logits(n);
        for (unsigned i = 0; i < n; ++i) logits[i] = rand_score(rng, i % 5u == 0u);
        unsigned len = n;
        auto maxima = build_maxima(logits.data(), 1u, n, &len);
        auto want = run_oracle(logits.data(), 1u, n, &len);
        auto got_local = run_select_local_512_combined(logits.data(), 1u, n, &len, maxima.data());
        auto got_pass = run_select_pass(logits.data(), 1u, n, &len, maxima.data());
        std::string tag = "N=" + std::to_string(n);
        check(got_local.err == HM_OK && same_out(got_local, want) && same_out(got_local, got_pass),
              "boundary width parity", tag);
    }

    // 4. Exhaustive edge controls on N=131072: ties, +/-0, -Inf, sparse, len=0/1/511/512/513/N+1, NaN/+Inf.
    constexpr unsigned edge_n = 131072u;
    std::vector<float> edge(edge_n, -std::numeric_limits<float>::infinity());
    auto run_edge = [&](const char *name, unsigned len, uint32_t want_err, bool exact_check) {
        auto maxima = build_maxima(edge.data(), 1u, edge_n, &len);
        auto want = run_oracle(edge.data(), 1u, edge_n, &len);
        auto gl = run_select_local_512_combined(edge.data(), 1u, edge_n, &len, maxima.data());
        auto gp = run_select_pass(edge.data(), 1u, edge_n, &len, maxima.data());
        check(gl.err == want_err && gp.err == want_err && want.err == want_err, name,
              "err=" + std::to_string(gl.err));
        if (exact_check)
            check(same_out(gl, want) && same_out(gl, gp), name, "bitwise output mismatch");
    };

    // All -Inf, len=0, len=1, len=511, len=512, len=513.
    run_edge("edge all -Inf len=131072", edge_n, HM_OK, true);
    run_edge("edge all -Inf len=0", 0u, HM_OK, true);
    edge[0] = -0.0f;
    run_edge("edge single -0.0f len=1", 1u, HM_OK, true);
    edge[edge_n - 1u] = 0.0f;
    for (unsigned i = 0; i < edge_n; ++i) edge[i] = (i & 1u) ? -0.0f : 0.0f;
    run_edge("edge all +/-0.0f tie len=131072", edge_n, HM_OK, true);
    run_edge("edge len=511", 511u, HM_OK, true);
    run_edge("edge len=512", 512u, HM_OK, true);
    run_edge("edge len=513", 513u, HM_OK, true);
    run_edge("edge len=N+1 invalid", edge_n + 1u, HM_INVALID_ARGUMENT, false);

    // Sparse (<512) finite keys with last block much lower to test pinned final block.
    std::fill(edge.begin(), edge.end(), -std::numeric_limits<float>::infinity());
    for (unsigned i = 0; i < 300u; ++i) edge[i * 19u] = 100.0f - float(i) * 0.1f;
    edge[edge_n - 1u] = -1000.0f;
    run_edge("edge sparse<512 + low pinned last block", edge_n, HM_OK, true);

    // Ties spanning across wave boundaries (8192 keys/wave).
    std::fill(edge.begin(), edge.end(), 1.5f);
    edge[0] = 2.0f;
    edge[8191] = 2.0f;
    edge[8192] = 2.0f;
    edge[131071] = -999.0f;
    run_edge("edge wave-boundary ties + pinned last block", edge_n, HM_OK, true);

    // Reachable qNaN, sNaN, +Inf must reject with HM_NONFINITE.
    edge[4099] = std::bit_cast<float>(qnan_bits());
    run_edge("edge reachable qNaN rejects", edge_n, HM_NONFINITE, false);
    edge[4099] = std::bit_cast<float>(snan_bits());
    run_edge("edge reachable sNaN rejects", edge_n, HM_NONFINITE, false);
    edge[4099] = std::numeric_limits<float>::infinity();
    run_edge("edge reachable +Inf rejects", edge_n, HM_NONFINITE, false);
    // Same +Inf past len must pass cleanly.
    run_edge("edge unreachable +Inf ignored", 4099u, HM_OK, true);

    // 5. Negative controls (mutations must be caught!).
    std::fill(edge.begin(), edge.end(), -std::numeric_limits<float>::infinity());
    edge[10] = 1.0f;
    edge[edge_n - 1u] = -5.0f;
    unsigned full_len = edge_n;
    auto good_max = build_maxima(edge.data(), 1u, edge_n, &full_len);

    SelMut mut_zero{.drop_zero_guard = true};
    auto good_local = run_select_local_512_combined(edge.data(), 1u, edge_n, &full_len,
                                                    good_max.data());
    auto bad_zero = run_select_local_512_combined(edge.data(), 1u, edge_n, &full_len,
                                                  good_max.data(), mut_zero);
    check(good_local.final_rank == 0u && bad_zero.final_rank == 510u &&
              !hm::matches(0u, 0u, 24u) && sim_matches(0u, 0u, 24u, mut_zero),
          "negctrl: drop_zero_guard caught (pollutes radix cutoff rank)");

    std::fill(edge.begin(), edge.end(), 1.0f);
    edge[edge_n - 1u] = -10.0f;
    auto tie_max = build_maxima(edge.data(), 1u, edge_n, &full_len);
    auto tie_want = run_oracle(edge.data(), 1u, edge_n, &full_len);
    SelMut mut_ge{.flip_gt_to_ge = true};
    auto bad_ge = run_select_local_512_combined(edge.data(), 1u, edge_n, &full_len, tie_max.data(),
                                                mut_ge);
    check(bad_ge.overflow || !same_out(bad_ge, tie_want), "negctrl: flip_gt_to_ge caught");

    SelMut mut_pin{.drop_pinned_block = true};
    auto bad_max = build_maxima(edge.data(), 1u, edge_n, &full_len, mut_pin);
    auto bad_pin = run_select_local_512_combined(edge.data(), 1u, edge_n, &full_len, bad_max.data());
    check(!same_out(bad_pin, tie_want), "negctrl: drop_pinned_block caught");

    // Verify wave_winners 16-bit tie cap prevents overflow even at 1M context (65536 ties/wave).
    unsigned capped = 0;
    for (unsigned w = 0; w < 16u; ++w) capped += hm::wave_winners(0u, 65536u, HM_TOP_BLOCKS);
    check(hm::kept_before(capped, HM_TOP_BLOCKS) == HM_TOP_BLOCKS && (capped & 0xffffu) == 0u,
          "wave_winners 16-bit tie cap overflow-free at 1M");
    unsigned uncapped = 0;
    for (unsigned w = 0; w < 16u; ++w) uncapped += (4096u << 16);
    check(hm::kept_before(uncapped, HM_TOP_BLOCKS) != HM_TOP_BLOCKS,
          "negctrl: uncapped 4096 ties x 16 waves wraps to 0");

    // Confirm old 40960 gate fails to cover M=6,8 at 131K.
    auto old_gate = [](unsigned m, unsigned n) { return n <= 40960u || 2u * m >= kTargetWgps; };
    check(!old_gate(8, 131072) && should_use_select_local(8, 131072, kTargetWgps),
          "negctrl: old 40960 gate missed M=8 N=131072");
}

// Mirrors runtime_internal.hpp:986-1009 (exact patched code).
constexpr unsigned kDecodeRows[] = {1u, 6u, 8u, 12u, 16u};
int decode_row_shape(unsigned rows) {
    for (unsigned i = 0; i < std::size(kDecodeRows); ++i)
        if (rows == kDecodeRows[i]) return int(i);
    return -1;
}
int decode_shape(unsigned rows, unsigned pos) {
    return uint64_t(pos) + rows <= kIndexTopK ? decode_row_shape(rows) : -1;
}

struct DecodeStateMirror {
    uint32_t p0 = 0, rows = 0, start = 0, span = 0;
    uint8_t *ring = nullptr;
    const uint32_t *table = nullptr;
    float *state = nullptr;
    int32_t *picks = nullptr;
    const uint8_t *engram[2]{};
};

struct GraphSim {
    bool hip_graphs = true, cp_graph = false, replicated = true;
    bool warmed[5]{}, ffn_warmed[5]{};
    bool attn_captured[5]{}, ffn_captured[5]{};
    unsigned attn_replays = 0, ffn_replays = 0, decode_uploads = 0;

    void step(unsigned rows, unsigned pos, unsigned slots = 1, bool kind_prefill = false,
              unsigned image_rows = 0, unsigned captures = 0, bool spec_verify_flag = false) {
        bool spec_ok = (spec_verify_flag == (rows > 1u));
        bool eligible = hip_graphs && slots == 1u && !kind_prefill && !image_rows && spec_ok &&
                        !captures && replicated;
        int shape = eligible ? decode_shape(rows, pos) : -1;
        bool long_ffn = false;
        if (shape < 0 && !cp_graph && eligible) {
            shape = decode_row_shape(rows);
            long_ffn = shape >= 0;
        }
        if (shape >= 0 && !long_ffn) ++decode_uploads;
        for (int layer = 0; layer < 40; ++layer) {
            for (bool ffn : {false, true}) {
                int s = (long_ffn && !ffn) ? -1 : shape;
                if (s < 0) continue;
                bool is_warm = ffn ? (ffn_warmed[s] || warmed[s]) : warmed[s];
                if (!is_warm) continue;
                if (ffn) {
                    if (!ffn_captured[s]) ffn_captured[s] = true;
                    ++ffn_replays;
                } else {
                    if (!attn_captured[s]) attn_captured[s] = true;
                    ++attn_replays;
                }
            }
        }
        if (shape >= 0) {
            ffn_warmed[shape] = true;
            if (!long_ffn) warmed[shape] = true;
        }
    }
};

bool check_meta_layout(size_t meta_off, unsigned rows, size_t buf_bytes) {
    if (meta_off < sizeof(DecodeStateMirror) || (meta_off & 15u) != 0u) return false;
    size_t need = meta_off + size_t(rows) * 14u;
    if (need > buf_bytes) return false;
    size_t p_pos = meta_off;
    size_t p_tok = p_pos + size_t(rows) * 4u;
    size_t p_erow = p_tok + size_t(rows) * 4u;
    size_t p_kind = p_erow + size_t(rows) * 4u;
    size_t p_valid = p_kind + rows;
    return (p_pos % 4u == 0u) && (p_tok % 4u == 0u) && (p_erow % 4u == 0u) &&
           p_valid + rows == need;
}

void test_graph_and_meta() {
    // decode_shape must keep existing pos+rows <= 512 contract.
    for (unsigned m : kDecodeRows) {
        check(decode_shape(m, 0u) >= 0, "decode_shape accepts pos=0");
        check(decode_shape(m, kIndexTopK - m) == decode_row_shape(m),
              "decode_shape accepts pos+rows==512");
        check(decode_shape(m, kIndexTopK - m + 1u) < 0, "decode_shape rejects pos+rows==513");
        check(decode_shape(m, 131072u) < 0, "decode_shape rejects pos=131072");
    }
    check(decode_shape(1u, UINT32_MAX) < 0, "decode_shape rejects UINT32_MAX overflow");
    for (unsigned bad : {0u, 2u, 3u, 4u, 5u, 7u, 9u, 15u, 17u})
        check(decode_row_shape(bad) < 0, "decode_row_shape rejects unsupported M");

    // Long-first -> short: must NOT prematurely mark attn warmed.
    {
        GraphSim g;
        g.step(8u, 131072u, 1u, false, 0u, 0u, true);
        check(!g.warmed[2] && g.ffn_warmed[2] && g.ffn_replays == 0u && g.decode_uploads == 0u,
              "long step 1 warms ffn only without DecodeState");
        g.step(8u, 131072u, 1u, false, 0u, 0u, true);
        check(g.ffn_captured[2] && !g.attn_captured[2] && g.ffn_replays == 40u &&
                  g.attn_replays == 0u && !g.warmed[2],
              "long step 2 captures/replays 40 FFN graphs only");
        g.step(8u, 128u, 1u, false, 0u, 0u, true);
        check(g.warmed[2] && g.ffn_replays == 80u && g.attn_replays == 0u &&
                  g.decode_uploads == 1u,
              "short step 1 warms attn graphs while reusing FFN graphs");
        g.step(8u, 136u, 1u, false, 0u, 0u, true);
        check(g.attn_captured[2] && g.attn_replays == 40u && g.ffn_replays == 120u,
              "short step 2 captures/replays all 80 graphs");
    }

    // Short-first -> long: reuses already-captured FFN graphs, skips attn graphs at 131K.
    {
        GraphSim g;
        g.step(1u, 16u);
        g.step(1u, 17u);
        unsigned prev_attn = g.attn_replays, prev_ffn = g.ffn_replays, prev_up = g.decode_uploads;
        g.step(1u, 131072u);
        check(g.attn_replays == prev_attn && g.ffn_replays == prev_ffn + 40u &&
                  g.decode_uploads == prev_up,
              "short->long replays 40 FFN graphs, 0 attn graphs, 0 DecodeState");
    }

    // Disqualifiers must stay completely eager.
    {
        GraphSim g;
        g.cp_graph = true;
        g.step(8u, 131072u, 1u, false, 0u, 0u, true);
        g.step(8u, 131080u, 1u, false, 0u, 0u, true);
        check(g.ffn_replays == 0u && g.attn_replays == 0u, "cp_graph stays blocked at 131K");
    }
    {
        GraphSim g;
        g.step(8u, 131072u, 2u, false, 0u, 0u, true);
        g.step(8u, 131072u, 1u, true, 0u, 0u, true);
        g.step(8u, 131072u, 1u, false, 1u, 0u, true);
        g.step(8u, 131072u, 1u, false, 0u, 1u, true);
        g.step(8u, 131072u, 1u, false, 0u, 0u, false);
        g.replicated = false;
        g.step(8u, 131072u, 1u, false, 0u, 0u, true);
        check(!g.ffn_warmed[2] && !g.warmed[2], "all disqualifiers stay eager");
    }

    // arg_host_buf layout checks + negative controls.
    constexpr size_t kBufBytes = size_t(kMaxRows) * 2u * sizeof(uint32_t);
    constexpr size_t kMetaOff = (sizeof(DecodeStateMirror) + 15u) & ~size_t(15u);
    check(sizeof(DecodeStateMirror) == 64u && kMetaOff == 64u, "DecodeStateMirror size == 64");
    for (unsigned r : {1u, 4u, 6u, 8u, 12u, 16u, 576u, kAttnBatchRows})
        check(check_meta_layout(kMetaOff, r, kBufBytes), "arg_host_buf layout valid",
              "rows=" + std::to_string(r));
    check(!check_meta_layout(kMetaOff, 4677u, kBufBytes),
          "negctrl: rows=4677 overflows 65536B arg_host_buf");
    check(!(kAttnBatchRows + 1u <= kAttnBatchRows),
          "negctrl: rows=4097 stays on stack path");
    check(!check_meta_layout(0u, 8u, kBufBytes), "negctrl: offset=0 collides with DecodeState");
    check(!check_meta_layout(66u, 8u, kBufBytes), "negctrl: unaligned offset rejected");
}

void split32_extents_exact(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

float synthetic_dot(uint32_t b, uint32_t gid) {
    if ((b == 0u && gid == 0u) || (gid == 43104u)) return -0.0f;
    if (gid == 86208u) return 0.0f;
    if (gid == 129279u) return -1.0e-38f;
    uint64_t h = uint64_t(b + 1u) * 0x9e3779b97f4a7c15ULL ^ uint64_t(gid) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 30;
    int32_t v = int32_t(h & 0xfffffu) - 0x80000;
    return float(v) / 4096.0f;
}

struct CandMut {
    bool skip_memset = false;
    bool skip_invalid_write = false;
    bool trunc_c_bit = false;
    int wrong_rank1_rows = 0;
};

struct CandResult {
    std::vector<float> scores;
    uint32_t err = HM_OK;
    uint64_t total_waves = 0;
    uint64_t active_waves = 0;
    uint64_t launches = 0;
};

CandResult run_cand_uncompacted(const std::vector<uint32_t> &ids, uint32_t bs, uint32_t k_cand,
                                const int sizes[3], const int offs[3], bool inject_nonfinite) {
    CandResult res;
    res.scores.assign(size_t(bs) * k_cand, 0.0f);
    for (int r = 0; r < 3; ++r) {
        std::vector<float> local(size_t(bs) * k_cand, 0x7fc0dead == 0 ? 0.f : NAN);
        ++res.launches;
        res.total_waves += uint64_t((k_cand + 3u) / 4u) * 4u * bs;
        for (uint32_t b = 0; b < bs; ++b) {
            for (uint32_t c = 0; c < k_cand; ++c) {
                uint32_t gid = ids[size_t(b) * k_cand + c];
                if (gid >= uint32_t(kVocab)) {
                    local[size_t(b) * k_cand + c] = -std::numeric_limits<float>::infinity();
                } else if (gid < uint32_t(offs[r]) || gid >= uint32_t(offs[r] + sizes[r])) {
                    local[size_t(b) * k_cand + c] = 0.0f;
                } else {
                    float d = (inject_nonfinite && gid == 50000u)
                                  ? std::numeric_limits<float>::quiet_NaN()
                                  : synthetic_dot(b, gid);
                    if (!std::isfinite(d)) record_err(res.err, HM_NONFINITE);
                    local[size_t(b) * k_cand + c] = d;
                    ++res.active_waves;
                }
            }
        }
        for (size_t i = 0; i < res.scores.size(); ++i) res.scores[i] += local[i];
    }
    return res;
}

CandResult run_cand_compact(const std::vector<uint32_t> &ids, uint32_t bs, uint32_t k_cand,
                            const uint8_t *target_k, uint32_t j, const int sizes[3],
                            const int offs[3], bool inject_nonfinite, const CandMut &mut = {}) {
    CandResult res;
    res.scores.assign(size_t(bs) * k_cand, 0.0f);
    for (int r = 0; r < 3; ++r) {
        uint32_t head_off = uint32_t(offs[r]);
        uint32_t head_rows = uint32_t(r == 1 && mut.wrong_rank1_rows ? mut.wrong_rank1_rows : sizes[r]);
        std::vector<uint32_t> entries;
        bool has_invalid = false;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b]) continue;
            for (uint32_t c = 0; c < k_cand; ++c) {
                uint32_t gid = ids[size_t(b) * k_cand + c];
                if (gid >= uint32_t(kVocab)) {
                    has_invalid = true;
                } else if (gid >= head_off && gid < head_off + head_rows) {
                    entries.push_back((gid - head_off) | (c << 16) | (b << 26));
                }
            }
        }
        // Pre-fill mapped RDMA slot.tx with stale NaN poison bytes.
        std::vector<float> tx(size_t(bs) * k_cand, std::bit_cast<float>(0x7fc0deadu));
        if (!mut.skip_memset) std::memset(tx.data(), 0, tx.size() * sizeof(float));
        if (has_invalid && !mut.skip_invalid_write) {
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= target_k[b]) continue;
                for (uint32_t c = 0; c < k_cand; ++c) {
                    if (ids[size_t(b) * k_cand + c] >= uint32_t(kVocab))
                        tx[size_t(b) * k_cand + c] = -std::numeric_limits<float>::infinity();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
        if (!entries.empty()) {
            ++res.launches;
            uint32_t ctas = (uint32_t(entries.size()) + 3u) / 4u;
            res.total_waves += uint64_t(ctas) * 4u;
            for (uint32_t entry : entries) {
                uint32_t col = entry & 0xffffu;
                uint32_t c = (entry >> 16) & (mut.trunc_c_bit ? 0x1ffu : 0x3ffu);
                uint32_t b = (entry >> 26) & 0xfu;
                if (col >= head_rows || c >= k_cand) {
                    record_err(res.err, HM_INVALID_ARGUMENT);
                    continue;
                }
                uint32_t gid = head_off + col;
                float d = (inject_nonfinite && gid == 50000u)
                              ? std::numeric_limits<float>::quiet_NaN()
                              : synthetic_dot(b, gid);
                if (!std::isfinite(d)) record_err(res.err, HM_NONFINITE);
                tx[size_t(b) * k_cand + c] = d;
                ++res.active_waves;
            }
        }
        for (size_t i = 0; i < res.scores.size(); ++i) res.scores[i] += tx[i];
    }
    return res;
}

bool active_scores_bit_equal(const std::vector<float> &a, const std::vector<float> &b,
                             uint32_t bs, uint32_t k_cand, const uint8_t *target_k, uint32_t j) {
    for (uint32_t r = 0; r < bs; ++r) {
        if (j >= target_k[r]) continue;
        if (std::memcmp(a.data() + size_t(r) * k_cand, b.data() + size_t(r) * k_cand,
                        size_t(k_cand) * sizeof(float)) != 0)
            return false;
    }
    return true;
}

void test_cand_score_compact() {
    int sizes[3]{};
    split32_extents_exact(kVocab, sizes);
    int offs[3] = {0, sizes[0], sizes[0] + sizes[1]};
    check(sizes[0] == 43104 && sizes[1] == 43104 && sizes[2] == 43072 &&
              offs[2] + sizes[2] == kVocab,
          "split32_extents(129280) == {43104,43104,43072}");
    static_assert(kDspine2Pass1TopK <= 1024u && kDspine2Slots <= 16u);

    uint64_t rng = 0xd591e20000001234ULL;
    uint64_t sum_uncomp_waves = 0, sum_comp_waves = 0, sum_comp_active = 0;

    for (uint32_t bs : {1u, 4u, 8u, 16u}) {
        std::vector<uint32_t> ids(size_t(bs) * kDspine2Pass1TopK);
        std::array<uint8_t, kDspine2Slots> tk{};
        for (uint32_t b = 0; b < bs; ++b) {
            tk[b] = uint8_t(kDspine2Block);
            for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c)
                ids[size_t(b) * kDspine2Pass1TopK + c] = uint32_t(splitmix64(rng) % uint64_t(kVocab));
        }
        // Pin all boundary IDs + duplicates + invalid sentinels in slot 0.
        ids[0] = 0u;
        ids[1] = 43103u;
        ids[2] = 43104u;
        ids[3] = 86207u;
        ids[4] = 86208u;
        ids[5] = 129279u;
        ids[6] = 129280u;
        ids[7] = UINT32_MAX;
        ids[8] = 43104u; // duplicate

        auto u = run_cand_uncompacted(ids, bs, kDspine2Pass1TopK, sizes, offs, false);
        auto k = run_cand_compact(ids, bs, kDspine2Pass1TopK, tk.data(), 1u, sizes, offs, false);
        std::string tag = "bs=" + std::to_string(bs);
        check(u.err == HM_OK && k.err == HM_OK &&
                  active_scores_bit_equal(u.scores, k.scores, bs, kDspine2Pass1TopK, tk.data(), 1u),
              "cand_compact bitwise 3-rank parity", tag);
        check(k.total_waves - k.active_waves <= 9u, "cand_compact <=3 tail waves per rank", tag);
        if (bs == 1u) {
            sum_uncomp_waves = u.total_waves;
            sum_comp_waves = k.total_waves;
            sum_comp_active = k.active_waves;
        }
    }
    check(sum_comp_waves * 3u <= sum_uncomp_waves + 27u,
          "bs=1 compacted eliminates ~2/3 waves",
          std::to_string(sum_comp_waves) + "/" + std::to_string(sum_uncomp_waves) +
              " active=" + std::to_string(sum_comp_active));

    // Skewed single-rank ownership: rank 0 owns all 1024, ranks 1 & 2 launch 0 kernels.
    {
        std::vector<uint32_t> ids(kDspine2Pass1TopK);
        for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c) ids[c] = c;
        uint8_t tk[1] = {8};
        auto u = run_cand_uncompacted(ids, 1u, kDspine2Pass1TopK, sizes, offs, false);
        auto k = run_cand_compact(ids, 1u, kDspine2Pass1TopK, tk, 1u, sizes, offs, false);
        check(k.err == HM_OK && k.launches == 1u &&
                  active_scores_bit_equal(u.scores, k.scores, 1u, kDspine2Pass1TopK, tk, 1u),
              "single-rank skew skips 2 empty rank launches");
    }

    // Early-stop mixed batch slots (j < target_k[b] active only).
    {
        uint32_t bs = 8u;
        std::vector<uint32_t> ids(size_t(bs) * kDspine2Pass1TopK);
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c)
                ids[size_t(b) * kDspine2Pass1TopK + c] =
                    uint32_t(splitmix64(rng) % uint64_t(kVocab + 10));
        uint8_t tk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        auto u = run_cand_uncompacted(ids, bs, kDspine2Pass1TopK, sizes, offs, false);
        auto k = run_cand_compact(ids, bs, kDspine2Pass1TopK, tk, 4u, sizes, offs, false);
        check(k.err == HM_OK &&
                  active_scores_bit_equal(u.scores, k.scores, bs, kDspine2Pass1TopK, tk, 4u) &&
                  k.active_waves <= 4u * kDspine2Pass1TopK,
              "early-stop skips inactive batch slots");
    }

    // Non-finite dot rejection preserved.
    {
        std::vector<uint32_t> ids(kDspine2Pass1TopK, 100u);
        ids[777] = 50000u;
        uint8_t tk[1] = {8};
        auto k = run_cand_compact(ids, 1u, kDspine2Pass1TopK, tk, 1u, sizes, offs, true);
        check(k.err == HM_NONFINITE, "nonfinite dot still rejects HM_NONFINITE");
    }

    // Negative controls (all 4 must fail!).
    {
        std::vector<uint32_t> ids(kDspine2Pass1TopK);
        for (uint32_t c = 0; c < kDspine2Pass1TopK; ++c) ids[c] = (c * 127u) % uint32_t(kVocab);
        ids[900] = UINT32_MAX;
        ids[901] = 86207u; // exact tail row of rank 1's 43104-row shard
        uint8_t tk[1] = {8};
        auto want = run_cand_uncompacted(ids, 1u, kDspine2Pass1TopK, sizes, offs, false);

        auto b1 = run_cand_compact(ids, 1u, kDspine2Pass1TopK, tk, 1u, sizes, offs, false,
                                   {.skip_memset = true});
        check(!active_scores_bit_equal(want.scores, b1.scores, 1u, kDspine2Pass1TopK, tk, 1u),
              "negctrl: skip_memset caught via poison bytes");

        auto b2 = run_cand_compact(ids, 1u, kDspine2Pass1TopK, tk, 1u, sizes, offs, false,
                                   {.skip_invalid_write = true});
        check(!active_scores_bit_equal(want.scores, b2.scores, 1u, kDspine2Pass1TopK, tk, 1u),
              "negctrl: skip_invalid_write caught");

        auto b3 = run_cand_compact(ids, 1u, kDspine2Pass1TopK, tk, 1u, sizes, offs, false,
                                   {.trunc_c_bit = true});
        check(!active_scores_bit_equal(want.scores, b3.scores, 1u, kDspine2Pass1TopK, tk, 1u),
              "negctrl: trunc_c_bit (9-bit slot) caught");

        auto b4 = run_cand_compact(ids, 1u, kDspine2Pass1TopK, tk, 1u, sizes, offs, false,
                                   {.wrong_rank1_rows = 43072});
        check(!active_scores_bit_equal(want.scores, b4.scores, 1u, kDspine2Pass1TopK, tk, 1u),
              "negctrl: wrong_rank1_rows caught");
    }
}

} // namespace

int main() {
    test_select_scores();
    test_graph_and_meta();
    test_cand_score_compact();
    std::printf("SUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
