// x02_head_pipeline.cpp — isolated host prototype for X02.
// Build:  g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -o x02 x02_head_pipeline.cpp
// Run:    ulimit -f 16384; taskset -c 1 ./x02
//
// No HIP, no model weights, no network. The head arithmetic below is a HOST MODEL of the
// v8 dispatch and reduction order, not a reproduction of GPU bits. What it reproduces exactly
// is the structure that decides bit-equality: which kernel path a row lands in, and whether the
// reduction order of a given (batch row, head row) pair depends on anything the formation can
// change. Byte accounting uses the real constants read from source.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------- 1. source constants
// runtime_internal.hpp:36 kHidden=5120, :37 kVocab=129280, :124 kSpecMaxRows, :133 kSpecQMaxHeadRows=43104
// dense.hip:685-742 + packed.hpp:256-268  -> passes(m) = max(1, ceil(m/128))
// loader.cpp:1738 w.head = head.weight, no scale arg -> head is BF16
struct Real {
    static constexpr uint32_t kHidden = 5120;
    static constexpr uint32_t kVocab = 129280;
    static constexpr uint32_t kHeadRowsRank = 43104;      // max per-rank shard
    static constexpr uint32_t kMTile = 128;               // persistent_prefill M-tile
    static constexpr uint32_t kRowDotLimit = 16;          // launch_rows ceiling
    static constexpr uint32_t kHeadChunkCap = 256;        // runtime_internal.hpp:269
    static constexpr uint32_t kSpecBatchRows = 576;       // runtime_internal.hpp:110
    static constexpr uint32_t kDsparkBlock = 5;           // public/drafters: dspark_block_size
    static constexpr uint32_t kDspine2Block = 8;          // runtime_internal.hpp:71
    static constexpr uint32_t kDspine2Pass1 = 1024;       // dspine2-config pass1_topk_cand
    static constexpr uint32_t kDflyBlock = 6;             // dfly2-config block_size
    static uint64_t head_bytes_rank() { return uint64_t(kHeadRowsRank) * kHidden * 2u; }
};

static uint32_t passes(uint32_t m) { return m ? (m + Real::kMTile - 1) / Real::kMTile : 0; }
static bool row_dot_path(uint32_t m) { return m && m <= Real::kRowDotLimit; }

// ---------------------------------------------------------------- 2. head arithmetic model
// Reduced shapes. kModel must satisfy k>=2048 && k%1024==0 so the dense_rows rotation is live
// (dense.hip:118  shift = (row*8) % groups, guarded by k>=2048 && !(k%1024)).
static constexpr uint32_t kModelK = 2048;
static constexpr uint32_t kModelHeadRows = 1024;
static constexpr uint32_t kCovVocab = 16384;   // coverage sweep only; keeps C/V in a useful range

static inline float expand(uint16_t b) {                       // BF16 -> FP32, exact
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {                                           // splitmix64
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform() { return float(next() >> 40) * (1.0f / 16777216.0f); }
    float normal() {                                            // Box-Muller, bounded
        float u = std::max(uniform(), 1e-7f), v = uniform();
        return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v);
    }
};

// dense_rows: one wave per output column, 4 accumulators, per-lane group walk rotated by
// shift=(head_row*8)%groups, then sum_wave (wave.hpp:45) descending XOR tree 16,8,4,2,1.
static float row_dot(const uint16_t *x, const uint16_t *w, uint32_t head_row, uint32_t k) {
    const uint32_t groups = k / 8;
    const uint32_t shift = (k >= 2048 && !(k % 1024)) ? (head_row * 8u) % groups : 0u;
    float v[32];
    for (uint32_t lane = 0; lane < 32; ++lane) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t step = lane; step < groups; step += 32) {
            uint32_t g = step + shift;
            if (g >= groups) g -= groups;
            const uint16_t *wp = w + size_t(head_row) * k + size_t(g) * 8;
            const uint16_t *xp = x + size_t(g) * 8;
            for (uint32_t j = 0; j < 8; ++j)
                acc[j % 4] = std::fmaf(expand(wp[j]), expand(xp[j]), acc[j % 4]);
        }
        v[lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    for (uint32_t mask : {16u, 8u, 4u, 2u, 1u}) {               // sum_wave butterfly
        float nv[32];
        for (uint32_t i = 0; i < 32; ++i) nv[i] = v[i] + v[i ^ mask];
        std::memcpy(v, nv, sizeof(v));
    }
    return v[0];
}
// prefill_tile: WMMA 16x16x16 K-tiles (dense.hip:424-450). Modelled as a K-tile walk with a
// fixed intra-tile tree. Structurally distinct from row_dot; exact hardware rounding unknown.
static float wmma_dot(const uint16_t *x, const uint16_t *w, uint32_t head_row, uint32_t k) {
    const uint16_t *wp = w + size_t(head_row) * k;
    float acc = 0.f;
    for (uint32_t z = 0; z < k; z += 16) {
        float q[4];
        for (uint32_t b = 0; b < 4; ++b) {
            float s0 = std::fmaf(expand(wp[z + 4 * b + 0]), expand(x[z + 4 * b + 0]), 0.f);
            float s1 = std::fmaf(expand(wp[z + 4 * b + 1]), expand(x[z + 4 * b + 1]), 0.f);
            float s2 = std::fmaf(expand(wp[z + 4 * b + 2]), expand(x[z + 4 * b + 2]), 0.f);
            float s3 = std::fmaf(expand(wp[z + 4 * b + 3]), expand(x[z + 4 * b + 3]), 0.f);
            q[b] = (s0 + s2) + (s1 + s3);
        }
        acc += (q[0] + q[1]) + (q[2] + q[3]);
    }
    return acc;
}
struct Head {
    std::vector<uint16_t> w;                                    // [head_rows][k]
    Head() : w(size_t(kModelHeadRows) * kModelK) {
        Rng r(0x02'5850'0001ULL);
        for (auto &e : w) {
            float f = r.normal() * 0.05f;
            if (!std::isfinite(f)) f = 0.f;
            e = bf16(f);
        }
    }
    // Full sweep over the first m batch rows, all columns, using the dispatched path.
    void sweep(const uint16_t *x, uint32_t m, float *out) const {
        const bool rd = row_dot_path(m);
        for (uint32_t r = 0; r < m; ++r)
            for (uint32_t c = 0; c < kModelHeadRows; ++c)
                out[size_t(r) * kModelHeadRows + c] =
                    rd ? row_dot(x + size_t(r) * kModelK, w.data(), c, kModelK)
                       : wmma_dot(x + size_t(r) * kModelK, w.data(), c, kModelK);
    }
    // Indexed readout: only the ids' head rows are touched (ops::dense_rows with ids).
    // Always the row-dot kernel family, so it matches sweep() only while m <= 16.
    void gather(const uint16_t *x, uint32_t m, const std::vector<uint32_t> &ids,
                float *out) const {
        for (uint32_t r = 0; r < m; ++r)
            for (size_t i = 0; i < ids.size(); ++i)
                out[size_t(r) * ids.size() + i] =
                    row_dot(x + size_t(r) * kModelK, w.data(), ids[i], kModelK);
    }
};
static std::vector<uint16_t> make_rows(uint32_t m, uint64_t seed) {
    std::vector<uint16_t> x(size_t(m) * kModelK);
    Rng r(seed);
    for (auto &e : x) {
        float f = r.normal() * 0.5f;
        if (!std::isfinite(f)) f = 0.f;
        e = bf16(f);
    }
    return x;
}
static bool bit_equal(const float *a, const float *b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// ---------------------------------------------------------------- 3. head row formation
struct Slot { uint32_t rows; };                                  // rows = anchor + drafts
// v8: slot-major source order (forward.cpp HeadRows::build) + head_chunk balancing
// (runtime_internal.hpp:899): chunks = ceil(total/256), rows = ceil(total/chunks).
static uint32_t v8_passes(uint32_t total, uint32_t *tiles_out = nullptr) {
    if (!total) return 0;
    const uint32_t cap = Real::kHeadChunkCap;
    uint32_t chunks = (total + cap - 1) / cap, rows = (total + chunks - 1) / chunks;
    uint32_t p = 0, left = total;
    for (uint32_t i = 0; i < chunks && left; ++i) {
        uint32_t n = std::min(rows, left);
        p += passes(n);
        left -= n;
    }
    if (tiles_out) *tiles_out = chunks;
    return p;
}
// Rows the depth-major formation actually sweeps before every slot is dead.
static uint32_t depth_major_rows(const std::vector<Slot> &slots,
                                 const std::vector<uint32_t> &accept) {
    uint32_t maxd = 0, rows = 0;
    for (auto &s : slots) maxd = std::max(maxd, s.rows);
    for (uint32_t d = 0; d < maxd; ++d) {
        uint32_t live = 0;
        for (size_t i = 0; i < slots.size(); ++i)
            if (d < slots[i].rows && d <= accept[i]) ++live;
        if (!live) break;
        rows += live;
    }
    return rows;
}
// Depth-major: order head rows by depth across slots, tile at the M-tile boundary, and stop
// at the frontier (a slot is dead once it rejects). Never more passes than v8, usually fewer.
static uint32_t depth_major_passes(const std::vector<Slot> &slots,
                                   const std::vector<uint32_t> &accept, uint32_t *sweeps_out) {
    uint32_t maxd = 0;
    for (auto &s : slots) maxd = std::max(maxd, s.rows);
    uint32_t p = 0, sweeps = 0, pending = 0;
    for (uint32_t d = 0; d < maxd; ++d) {
        uint32_t live = 0;
        for (size_t i = 0; i < slots.size(); ++i)
            if (d < slots[i].rows && d <= accept[i]) ++live;   // accept[i] = last depth used
        if (!live) break;
        pending += live;
        if (pending >= Real::kMTile) {                          // close a full M-tile
            p += 1;
            ++sweeps;
            pending -= Real::kMTile;
        }
    }
    if (pending) { p += 1; ++sweeps; }
    if (sweeps_out) *sweeps_out = sweeps;
    return p;
}
// v8 lazy behaviour: eager for all-greedy (prepare sweeps every chunk), per-chunk for sampled.
static uint32_t v8_frontier_passes(const std::vector<Slot> &slots,
                                   const std::vector<uint32_t> &accept) {
    // slot-major order, chunks of v8's balanced size, eager sweep of every chunk that holds a
    // row of any slot (a chunk is loaded whole as soon as one of its rows is requested).
    uint32_t total = 0;
    for (auto &s : slots) total += s.rows;
    if (!total) return 0;
    uint32_t cap = Real::kHeadChunkCap, chunks = (total + cap - 1) / cap;
    uint32_t rows = (total + chunks - 1) / chunks, p = 0, base = 0;
    std::vector<uint32_t> start(slots.size() + 1, 0);
    for (size_t i = 0; i < slots.size(); ++i) start[i + 1] = start[i] + slots[i].rows;
    for (uint32_t c = 0; c < chunks; ++c) {
        uint32_t first = c * rows, last = std::min(first + rows, total);
        bool needed = false;
        for (size_t i = 0; i < slots.size() && !needed; ++i) {
            uint32_t lo = start[i], hi = std::min(start[i] + slots[i].rows, start[i] + accept[i] + 1);
            if (lo < last && hi > first) needed = true;
        }
        if (needed) p += passes(last - first);
        base = last;
    }
    (void)base;
    return p;
}

// ---------------------------------------------------------------- 4. candidate inheritance
struct Cand { std::vector<uint32_t> ids; };
static std::vector<uint32_t> topc(const float *logits, uint32_t n, uint32_t c) {
    std::vector<uint32_t> idx(n);
    for (uint32_t i = 0; i < n; ++i) idx[i] = i;
    c = std::min(c, n);
    std::partial_sort(idx.begin(), idx.begin() + c, idx.end(),
                      [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    idx.resize(c);
    return idx;
}
static std::vector<uint32_t> unite(std::vector<std::vector<uint32_t>> parts, uint32_t budget) {
    std::vector<uint32_t> all;
    for (auto &p : parts) all.insert(all.end(), p.begin(), p.end());
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    if (all.size() > budget) all.resize(budget);                // budget keeps the sweep bounded
    return all;
}

int main() {
    std::printf("X02 host prototype. Model shapes: k=%u head_rows=%u (reduced).\n",
                kModelK, kModelHeadRows);
    std::printf("Real head pass bytes/rank = %llu (%.1f MiB), cluster %.3f GiB.\n\n",
                (unsigned long long)Real::head_bytes_rank(),
                double(Real::head_bytes_rank()) / 1048576.0,
                double(Real::head_bytes_rank()) * 3.0 / 1073741824.0);

    // ---- 4.1 cost model
    std::printf("[1] weight passes for a single head launch of m rows "
                "(dense.hip:685-742 + packed.hpp:256-268)\n");
    for (uint32_t m : {1u, 9u, 16u, 17u, 64u, 72u, 128u, 129u, 256u, 257u, 520u})
        std::printf("    m=%-4u path=%-6s passes=%u\n", m,
                    row_dot_path(m) ? "rowdot" : "wmma", passes(m));

    // ---- 4.2 differential
    Head head;
    std::printf("\n[2] differential: does the formation preserve target bits?\n");
    {
        // Target rows: identical (path, order) must give identical bits regardless of the
        // order rows appear in the launch. Row-dot path: rotation depends only on head row.
        auto x = make_rows(12, 11);
        std::vector<float> a(size_t(12) * kModelHeadRows), b(a.size());
        head.sweep(x.data(), 12, a.data());
        auto x2 = x;
        std::vector<uint32_t> perm = {5, 0, 11, 3, 7, 1, 9, 2, 10, 4, 8, 6};
        std::vector<uint16_t> xr(x2.size());
        for (uint32_t i = 0; i < 12; ++i)
            std::memcpy(xr.data() + size_t(i) * kModelK, x2.data() + size_t(perm[i]) * kModelK,
                        kModelK * sizeof(uint16_t));
        head.sweep(xr.data(), 12, b.data());
        bool ok = true;
        for (uint32_t i = 0; i < 12 && ok; ++i)
            ok = bit_equal(a.data() + size_t(perm[i]) * kModelHeadRows,
                           b.data() + size_t(i) * kModelHeadRows, kModelHeadRows);
        std::printf("    row reorder inside m=12 row-dot launch: bit-identical = %s\n",
                    ok ? "PASS" : "FAIL");
        // Negative control: the same rows split across the 16/17 path boundary.
        auto x3 = make_rows(17, 12);
        std::vector<float> c17(size_t(17) * kModelHeadRows), c16(size_t(16) * kModelHeadRows);
        head.sweep(x3.data(), 17, c17.data());
        head.sweep(x3.data(), 16, c16.data());
        bool same = bit_equal(c17.data(), c16.data(), size_t(16) * kModelHeadRows);
        std::printf("    NEGATIVE CONTROL 16 vs 17 rows (rowdot vs wmma): identical = %s "
                    "(must be false)\n", same ? "true  <-- BAD" : "false <-- expected");
    }

    // ---- 4.3 gather vs full sweep
    std::printf("\n[3] drafter gather readout vs full sweep, same columns\n");
    {
        auto x = make_rows(8, 21);
        std::vector<float> full(size_t(8) * kModelHeadRows);
        head.sweep(x.data(), 8, full.data());
        std::vector<uint32_t> ids = {0, 7, 64, 129, 511, 900, 1023};
        std::vector<float> g(size_t(8) * ids.size());
        head.gather(x.data(), 8, ids, g.data());
        bool ok = true;
        for (uint32_t r = 0; r < 8 && ok; ++r)
            for (size_t i = 0; i < ids.size() && ok; ++i)
                ok = bit_equal(&full[size_t(r) * kModelHeadRows + ids[i]],
                               &g[size_t(r) * ids.size() + i], 1);
        std::printf("    m=8  (row-dot both sides): bit-identical = %s\n", ok ? "PASS" : "FAIL");
        auto x2 = make_rows(20, 22);
        std::vector<float> full2(size_t(20) * kModelHeadRows);
        head.sweep(x2.data(), 20, full2.data());
        std::vector<float> g2(size_t(20) * ids.size());
        head.gather(x2.data(), 20, ids, g2.data());
        bool ok2 = true;
        for (uint32_t r = 0; r < 20 && ok2; ++r)
            for (size_t i = 0; i < ids.size() && ok2; ++i)
                ok2 = bit_equal(&full2[size_t(r) * kModelHeadRows + ids[i]],
                                &g2[size_t(r) * ids.size() + i], 1);
        std::printf("    m=20 (full=wmma, gather=rowdot): bit-identical = %s "
                    "(must be false)\n", ok2 ? "true  <-- BAD" : "false <-- expected");
    }

    // ---- 4.4 losslessness of the proposal path
    std::printf("\n[4] proposal source cannot move a greedy token (context-dependent target)\n");
    {
        const uint32_t V = 96, K = 4, N = 96;
        // Deterministic context-dependent target: the row distribution is a function of the
        // emitted prefix, so a wrong proposal really does change the continuation.
        auto logits_of = [&](const std::vector<uint32_t> &pre, std::vector<float> &out) {
            uint64_t h = 0x9e3779b97f4a7c15ULL;
            for (uint32_t t : pre) h ^= uint64_t(t) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            Rng r(h);
            out.resize(V);
            for (auto &v : out) v = r.normal();
        };
        auto argmax_of = [&](const std::vector<uint32_t> &pre) {
            std::vector<float> l;
            logits_of(pre, l);
            uint32_t a = 0;
            for (uint32_t c = 1; c < V; ++c)
                if (l[c] > l[a]) a = c;
            return a;
        };
        // proposal sources
        auto perfect = [&](const std::vector<uint32_t> &pre, uint32_t *d) {
            std::vector<uint32_t> ctx = pre;
            for (uint32_t j = 0; j < K; ++j) { d[j] = argmax_of(ctx); ctx.push_back(d[j]); }
        };
        auto random_src = [&](const std::vector<uint32_t> &pre, uint32_t *d) {
            Rng r(0xbadULL + pre.size());
            for (uint32_t j = 0; j < K; ++j) d[j] = uint32_t(r.next() % V);
        };
        // The X02 mechanism: propose only inside a candidate set inherited from the previous
        // round's target rows, scored by a perturbed drafter.
        auto inherited = [&](const std::vector<uint32_t> &pre, uint32_t *d) {
            std::vector<uint32_t> ctx = pre;
            for (uint32_t j = 0; j < K; ++j) {
                std::vector<float> l;
                logits_of(ctx, l);
                // candidate set: top-8 of this row's target distribution (stands in for the
                // union inherited from the previous round, including rejected lanes)
                auto cand = topc(l.data(), V, 8);
                Rng r(0xfeedULL + ctx.size() * 131u);
                uint32_t best = cand[0];
                float bestv = -1e30f;
                for (uint32_t c : cand) {
                    float v = l[c] + r.normal() * 0.35f;
                    if (v > bestv) { bestv = v; best = c; }
                }
                d[j] = best;
                ctx.push_back(d[j]);
            }
        };
        // mode 0 = correct verifier, mode 1 = broken (emits the proposal on rejection)
        auto run = [&](int source, int mode, std::vector<uint32_t> &out, uint32_t &accepted) {
            out.clear();
            accepted = 0;
            std::vector<uint32_t> ctx;
            uint32_t drafts[K];
            while (out.size() < N) {
                if (source == 0) perfect(ctx, drafts);
                else if (source == 1) random_src(ctx, drafts);
                else inherited(ctx, drafts);
                uint32_t a = 0;
                bool rejected = false;
                for (uint32_t j = 0; j < K && out.size() < N; ++j) {
                    uint32_t want = argmax_of(ctx);
                    if (drafts[j] != want) {
                        out.push_back(mode ? drafts[j] : want);   // broken emits the proposal
                        ctx.push_back(out.back());
                        rejected = true;
                        break;
                    }
                    out.push_back(drafts[j]);
                    ctx.push_back(drafts[j]);
                    ++a;
                }
                if (!rejected && out.size() < N) {
                    uint32_t want = argmax_of(ctx);
                    out.push_back(mode ? drafts[K - 1] : want);
                    ctx.push_back(out.back());
                }
                accepted += a;
            }
        };
        std::vector<uint32_t> plain;
        {
            std::vector<uint32_t> ctx;
            while (plain.size() < N) { uint32_t t = argmax_of(ctx); plain.push_back(t); ctx.push_back(t); }
        }
        std::vector<uint32_t> s0, s1, s2, sb;
        uint32_t a0 = 0, a1 = 0, a2 = 0, ab = 0;
        run(0, 0, s0, a0);
        run(1, 0, s1, a1);
        run(2, 0, s2, a2);
        run(1, 1, sb, ab);
        std::printf("    plain greedy vs perfect proposal   : identical = %s (accepted %u)\n",
                    s0 == plain ? "PASS" : "FAIL", a0);
        std::printf("    plain greedy vs random proposal    : identical = %s (accepted %u)\n",
                    s1 == plain ? "PASS" : "FAIL", a1);
        std::printf("    plain greedy vs inherited-candidate: identical = %s (accepted %u)\n",
                    s2 == plain ? "PASS" : "FAIL", a2);
        std::printf("    NEGATIVE CONTROL broken verifier   : differs   = %s (must be true)\n",
                    sb != plain ? "true  <-- expected" : "false <-- BAD");
    }

    // ---- 4.5 formation A pass counts
    std::printf("\n[5] target head passes per round (frontier-aware)\n");
    std::printf("    %-4s %-5s %-6s %-8s %-8s %-9s %-8s %-7s %s\n", "S", "K", "rows",
                "v8eager", "v8lazy", "depthmaj", "swept", "saved", "path");
    for (uint32_t S : {1u, 2u, 4u, 8u}) {
        for (uint32_t K : {1u, 4u, 8u, 16u, 64u}) {
            std::vector<Slot> slots(S, Slot{K + 1});
            uint32_t total = S * (K + 1);
            if (total > Real::kSpecBatchRows) continue;
            // accept[i] = last depth the verifier still needs. Deterministic synthetic profile:
            // geometric-ish acceptance, capped by K. No real acceptance data is available.
            std::vector<uint32_t> accept(S);
            Rng r(1000 + S * 31 + K);
            for (uint32_t i = 0; i < S; ++i) {
                uint32_t a = 0;
                while (a < K && r.uniform() < 0.72f) ++a;
                accept[i] = a;
            }
            uint32_t eager = v8_passes(total);
            uint32_t lazy = v8_frontier_passes(slots, accept);
            uint32_t sweeps = 0;
            uint32_t dm = depth_major_passes(slots, accept, &sweeps);
            uint32_t swept = depth_major_rows(slots, accept);
            // Path-class pinning: if the original launch is WMMA (total >= 17) the formation
            // must not drop into the row-dot kernel. Pad to 17 rows; passes(17)=1=passes(m<=16),
            // so pinning is free in weight passes.
            const bool orig_wmma = !row_dot_path(total), new_wmma = !row_dot_path(swept);
            const bool pin = orig_wmma && !new_wmma;
            if (pin) dm = std::max(dm, passes(17));
            std::printf("    %-4u %-5u %-6u %-8u %-8u %-9u %-8u %-7d %s\n", S, K, total, eager,
                        lazy, dm, swept, int(lazy) - int(dm),
                        pin ? "pin17" : (orig_wmma ? "wmma" : "rowdot"));
        }
    }

    // ---- 4.6 pipeline B byte accounting
    std::printf("\n[6] drafter head reads per round, real bytes (BF16 head, 43104x5120/rank)\n");
    std::printf("    %-4s %-6s %-9s %-11s %-12s %-14s %s\n", "S", "rows_d", "v8 passes",
                "v8 MiB/rank", "gather MiB", "tiled16 MiB", "eliminated");
    for (uint32_t S : {1u, 2u, 4u, 8u}) {
        uint32_t rows_d = S * Real::kDsparkBlock;
        uint32_t v8p = passes(rows_d);
        const uint32_t budget = 1024;                       // inherited candidate budget
        double one = double(budget) * Real::kHidden * 2.0 / 1048576.0;
        // Tiling the gather to <=16 rows keeps the row-dot kernel on both sides, which is the
        // only configuration that is bit-exact with a full sweep (see [3]).
        uint32_t tiles = (rows_d + Real::kRowDotLimit - 1) / Real::kRowDotLimit;
        double tiled = one * double(tiles);
        double v8_mib = double(v8p) * double(Real::head_bytes_rank()) / 1048576.0;
        std::printf("    %-4u %-6u %-9u %-11.1f %-12.1f %-14.1f %.1f%%\n", S, rows_d, v8p,
                    v8_mib, one, tiled, 100.0 * (1.0 - tiled / v8_mib));
    }
    std::printf("    note: DSpine2 and DFly2 split the draft batch into greedy and sampled\n"
                "          groups (spec.cpp:1433-1447, 1500-1519), so a mixed batch pays TWO\n"
                "          drafter head passes per round. DSpark does not split: one pass.\n");

    // ---- 4.7 coverage sensitivity
    // Synthetic only. Real coverage needs the real drafter and target and is UNMEASURED.
    std::printf("\n[7] coverage of the drafter argmax by the inherited set (synthetic, "
                "V=%u)\n", kCovVocab);
    std::printf("    %-7s %-8s %-8s %-8s %-10s %s\n", "C", "C/V", "drift", "sigma", "lanes",
                "coverage");
    for (uint32_t C : {64u, 256u, 1024u}) {
        for (float drift : {0.80f}) {
            for (float sigma : {0.10f, 0.50f, 1.00f, 2.00f, 4.00f}) {
                Rng r(77 + C);
                std::vector<float> b0(kCovVocab);
                for (auto &v : b0) v = r.normal();
                std::vector<float> dv(kCovVocab);
                for (auto &v : dv) v = r.normal() * drift;
                uint32_t trials = 200, hit = 0;
                const uint32_t lanes = 5;                     // anchor + 4 drafts
                std::vector<float> lj(kCovVocab), dr(kCovVocab);
                for (uint32_t t = 0; t < trials; ++t) {
                    std::vector<std::vector<uint32_t>> parts;
                    for (uint32_t j = 0; j < lanes; ++j) {
                        for (uint32_t c = 0; c < kCovVocab; ++c)
                            lj[c] = b0[c] + dv[c] * float(j);
                        parts.push_back(topc(lj.data(), kCovVocab, C));
                    }
                    auto U = unite(parts, 4 * C);
                    uint32_t arg = 0;
                    for (uint32_t c = 0; c < kCovVocab; ++c) {
                        dr[c] = b0[c] + r.normal() * sigma;
                        if (dr[c] > dr[arg]) arg = c;
                    }
                    if (std::binary_search(U.begin(), U.end(), arg)) ++hit;
                }
                std::printf("    %-7u %-8.4f %-8.2f %-8.2f %-10u %.3f\n", C,
                            double(C) / double(kCovVocab), drift, sigma, lanes,
                            double(hit) / double(trials));
            }
        }
    }

    // ---- 4.7b break-even coverage
    // The saved drafter pass is head_pass / round_bytes of a round. Losing accepted tokens
    // costs whole rounds. Solve for the coverage at which the two cancel.
    std::printf("\n[7b] break-even coverage (K=8 drafts, drafter accuracy a = P(proposal is "
                "the target argmax))\n");
    std::printf("    %-8s %-12s %-14s %-16s %s\n", "a", "L(a)", "head share", "max cost rise",
                "min coverage");
    const double head_share = 0.033;   // 1.32 GB of a ~40 GB solo round; see REPORT.md
    for (double a : {0.50, 0.70, 0.85, 0.95}) {
        auto length = [&](double acc) {
            double s = 0.0, p = 1.0;
            for (uint32_t j = 0; j < 8; ++j) { p *= acc; s += p; }
            return s + 1.0;                              // +1 for the emitted correction/bonus
        };
        double L0 = length(a);
        double budget = head_share;                     // allowed relative cost rise
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 60; ++it) {               // bisection on coverage
            double mid = 0.5 * (lo + hi);
            double L1 = length(a * mid);
            if (L0 / L1 - 1.0 > budget) lo = mid; else hi = mid;
        }
        std::printf("    %-8.2f %-12.3f %-14.3f %-16.3f %.4f\n", a, L0, head_share, budget, hi);
    }

    // ---- 4.8 impossibility witness
    std::printf("\n[8] witness: can one launch hold both roles?\n");
    {
        // Event graph for one session over R rounds. Two events per round:
        //   D(r) = drafter readout row   T(r) = target verify row
        // Edges, from source:
        //   D(r) -> T(r)  spec.cpp:540 writes logits, argmax writes s.pending_drafts, and
        //                 forward.cpp:3130 copies pending_drafts into plan.rows[].token_id,
        //                 which is the embedding input of the target verify row.
        //   T(r) -> D(r+1) the target head emits the token that seeds the next drafter row
        //                 (spec.cpp:1134 requests[i] = {w.seq, w.seq->offer.anchor}).
        const uint32_t R = 6, N = 2 * R;
        auto id = [&](uint32_t r, bool d) { return 2 * r + (d ? 0 : 1); };
        std::vector<std::vector<uint8_t>> reach(N, std::vector<uint8_t>(N, 0));
        auto add = [&](uint32_t a, uint32_t b) { reach[a][b] = 1; };
        for (uint32_t r = 0; r < R; ++r) {
            add(id(r, true), id(r, false));
            if (r + 1 < R) add(id(r, false), id(r + 1, true));
        }
        for (uint32_t k = 0; k < N; ++k)                  // transitive closure
            for (uint32_t i = 0; i < N; ++i)
                if (reach[i][k])
                    for (uint32_t j = 0; j < N; ++j)
                        if (reach[k][j]) reach[i][j] = 1;
        uint32_t incomparable = 0, pairs = 0;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t s = 0; s < R; ++s) {
                ++pairs;
                if (!reach[id(r, true)][id(s, false)] && !reach[id(s, false)][id(r, true)])
                    ++incomparable;
            }
        std::printf("    one session: (drafter row, target row) pairs = %u, incomparable = %u\n",
                    pairs, incomparable);
        std::printf("    -> no drafter readout row is ever simultaneously knowable with any\n"
                    "       target verify row of the same session, at any round offset.\n");
        // Minimum launches: two events may share a launch only if incomparable.
        uint32_t launches = 0;
        {
            std::vector<uint8_t> used(N, 0);
            for (uint32_t i = 0; i < N; ++i) {
                if (used[i]) continue;
                ++launches;
                used[i] = 1;
                for (uint32_t j = i + 1; j < N; ++j)
                    if (!used[j] && !reach[i][j] && !reach[j][i]) { used[j] = 1; break; }
            }
        }
        std::printf("    min head-reading launches for %u rounds = %u -> %.1f passes/round\n",
                    R, launches, double(launches) / double(R));
        // Two sessions: cross-session pairs are incomparable, so they can share a launch.
        // Does offsetting the phases buy anything? passes per round, not per step.
        for (uint32_t S : {1u, 2u, 4u, 8u}) {
            double lockstep = 2.0 / double(S);              // 2 sweeps/step, S rounds/step
            double stagger = 1.0 / (double(S) / 2.0);       // 1 sweep/step, S/2 rounds/step
            std::printf("    S=%-2u passes/round: lockstep %.3f, phase-staggered %.3f -> %s\n",
                        S, lockstep, stagger,
                        std::abs(lockstep - stagger) < 1e-9 ? "identical, no gain"
                                                            : "DIFFERENT");
        }
    }
    std::printf("\ndone\n");
    return 0;
}
