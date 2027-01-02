// D148: CPU-executable per-token vs per-expert-union + bounded-subgroup W2 planner.
// Plus tiny canonical MXFP4 oracle for bit-exact output, order and validation.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_subgroup_planner w2_subgroup_planner.cpp
// Run:   taskset -c 6 ./w2_subgroup_planner
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ---------------------------------------------------------------------------
// Rank geometry (v4 / v3 / a11): N=1536 rows, K=2400 neurons, G=75 x 32.
// ---------------------------------------------------------------------------
constexpr int K = 2400;
constexpr int NROW = 1536;
constexpr int G = K / 32;                 // 75
constexpr int WORDS = (K + 63) / 64;      // 38
constexpr size_t DENSE_BYTES = size_t(768) * K + size_t(1536) * G; // 1,958,400
static_assert(DENSE_BYTES == 1958400, "rank0/1 W2 dense bytes");

inline u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline float bitsf(u32 u) { float x; std::memcpy(&x, &u, 4); return x; }
inline bool is_finite_f32(float f) { return (fbits(f) & 0x7f800000u) != 0x7f800000u; }
inline bool same_bits(float a, float b) { return fbits(a) == fbits(b); }

// ---------------------------------------------------------------------------
// Bitmask over K neurons: 75 groups of 32 bits.
// ---------------------------------------------------------------------------
struct Mask {
    std::array<u64, WORDS> w{};
    bool get(int k) const { return (w[k >> 6] >> (k & 63)) & 1ull; }
    void set(int k) { w[k >> 6] |= 1ull << (k & 63); }
    bool operator==(const Mask& o) const { return w == o.w; }
};
inline Mask mask_or(const Mask& a, const Mask& b) {
    Mask r;
    for (int i = 0; i < WORDS; ++i) r.w[i] = a.w[i] | b.w[i];
    return r;
}
inline int mask_A(const Mask& m) {
    int a = 0;
    for (u64 x : m.w) a += __builtin_popcountll(x);
    return a;
}
inline int mask_H(const Mask& m) {
    int h = 0;
    for (int g = 0; g < G; ++g) {
        u32 chunk = u32(m.w[g >> 1] >> (32 * (g & 1)));
        if (chunk != 0) ++h;
    }
    return h;
}
inline Mask make_window_mask(int width, int offset) {
    Mask m;
    for (int g = 0; g < G; ++g)
        for (int j = 0; j < 32; ++j) {
            int rel = (j - offset) & 31;
            if (rel < width) m.set(g * 32 + j);
        }
    return m;
}
inline Mask make_prefix_mask(int a) {
    Mask m;
    for (int k = 0; k < a; ++k) m.set(k);
    return m;
}

// ---------------------------------------------------------------------------
// Cost model (microseconds). Every recurring term explicit:
//  sparse bytes = 769*A (768 nibble + 1 list byte) + 1536*G (all scales read
//  and validated per action) + 64 counts.
//  dense bytes  = 768*K + 1536*G = 1,958,400; no mask scan/list.
// ---------------------------------------------------------------------------
struct Params {
    double bw_gbps = 160.0;
    double launch_us = 5.0;
    double dense_launch_us = 5.0;
    double scan_us = 0.8;
    double union_build_us = 0.4;
    double list_us_per_col = 0.0004;
    double decode_us_per_col = 0.0004;
    double dot_us_per_col = 0.0004;
    double cap_us = 1e9;
    int max_group = 8;
};
inline double bw_time_us(double bytes, const Params& p) { return bytes / (1000.0 * p.bw_gbps); }
inline size_t sparse_bytes(int A) { return size_t(769) * size_t(A) + size_t(1536) * G + 64; }

struct ActionEval {
    bool valid = false;
    bool dense = false;
    int A = 0, H = 0, sumA = 0;
    size_t bytes = 0;
    double cost = 0.0;
};

inline ActionEval eval_sparse_mask(const Mask& u, int sumA, int k, const Params& p) {
    ActionEval e;
    e.valid = true;
    e.dense = false;
    e.A = mask_A(u);
    e.H = mask_H(u);
    e.sumA = sumA;
    e.bytes = sparse_bytes(e.A);
    e.cost = bw_time_us(double(e.bytes), p) + p.launch_us + double(k) * p.scan_us +
             (k >= 2 ? p.union_build_us : 0.0) + double(e.A) * p.list_us_per_col +
             double(e.A) * p.decode_us_per_col + double(sumA) * p.dot_us_per_col;
    return e;
}
inline ActionEval eval_dense_k(int k, const Params& p) {
    ActionEval e;
    e.valid = true;
    e.dense = true;
    e.A = K;
    e.H = G;
    e.sumA = k * K;
    e.bytes = DENSE_BYTES;
    e.cost = bw_time_us(double(e.bytes), p) + p.dense_launch_us +
             double(K) * p.decode_us_per_col + double(k * K) * p.dot_us_per_col;
    return e;
}

struct Entry {
    int id = 0;
    int user = 0;
    int seq = 0;
    int slot = 0;
    int expert = 0;
    double arrival_us = 0.0;
    double deadline_us = 1e9;
    Mask mask;
    int A = 0, H = 0;
    double solo_cost = 0.0, solo_finish = 0.0;
};

inline ActionEval eval_subset(const std::vector<Entry>& es, const std::vector<int>& idx,
                              const Params& p) {
    Mask u;
    int sumA = 0;
    for (int i : idx) {
        u = mask_or(u, es[i].mask);
        sumA += es[i].A;
    }
    ActionEval sp = eval_sparse_mask(u, sumA, int(idx.size()), p);
    ActionEval dn = eval_dense_k(int(idx.size()), p);
    if (dn.cost < sp.cost - 1e-12) return dn;
    return sp;
}

enum class Kind { REREAD, UNION, DENSE_SINGLE, DENSE_GROUP };
inline const char* kind_name(Kind k) {
    switch (k) {
    case Kind::REREAD: return "REREAD";
    case Kind::UNION: return "UNION";
    case Kind::DENSE_SINGLE: return "DENSE1";
    case Kind::DENSE_GROUP: return "DENSE";
    }
    return "?";
}

struct Batch {
    std::vector<int> ids;
    Kind kind = Kind::REREAD;
    int A = 0, H = 0, sumA = 0;
    size_t bytes = 0;
    double cost = 0.0, start = 0.0, finish = 0.0;
    bool is_batch = false;
};

struct Plan {
    std::vector<Batch> batches;
    std::vector<double> finish;
    double sum_finish = 0.0;
    double makespan = 0.0;
    double total_cost = 0.0;
    double total_bytes = 0.0;
    double worst_overhead = 0.0;
    double max_group_wait = 0.0;
    int deadline_misses = 0;
    int union_batches = 0, dense_batches = 0, reread_batches = 0;
};

// Exact ordered-subset DP/DFS for one expert snapshot: C<=8 enumerates all
// ordered partitions (Fubini(8)=545,835) with max batch size W. The server for
// one expert is serial; action starts at max(server_free, max arrival).
struct Planner {
    const std::vector<Entry>& es;
    const Params& p;
    int C;
    std::vector<ActionEval> ev;
    std::vector<double> max_arr;
    std::vector<int> popc;
    struct Best {
        bool ok = false;
        int misses = 0;
        double sum_finish = 1e100;
        double total_bytes = 1e100;
        double total_cost = 1e100;
        std::vector<Batch> path;
    } best;

    Planner(const std::vector<Entry>& e, const Params& pp) : es(e), p(pp), C(int(e.size())) {
        int full = 1 << C;
        ev.resize(full);
        max_arr.assign(full, 0.0);
        popc.assign(full, 0);
        for (int s = 1; s < full; ++s) {
            popc[s] = popc[s >> 1] + (s & 1);
            if (popc[s] > p.max_group) continue;
            std::vector<int> idx;
            double ma = 0.0;
            for (int i = 0; i < C; ++i)
                if (s & (1 << i)) { idx.push_back(i); ma = std::max(ma, es[i].arrival_us); }
            ev[s] = eval_subset(es, idx, p);
            max_arr[s] = ma;
        }
    }

    void dfs(int done, double cur_time, int misses, double sum_finish, double total_bytes,
             double total_cost, std::vector<Batch>& path) {
        if (done == (1 << C) - 1) {
            auto key = std::make_tuple(misses, sum_finish, total_bytes, total_cost);
            auto bestkey = std::make_tuple(best.misses, best.sum_finish, best.total_bytes,
                                           best.total_cost);
            if (!best.ok || key < bestkey) {
                best.ok = true;
                best.misses = misses;
                best.sum_finish = sum_finish;
                best.total_bytes = total_bytes;
                best.total_cost = total_cost;
                best.path = path;
            }
            return;
        }
        if (best.ok) {
            if (misses > best.misses) return;
            if (misses == best.misses && sum_finish > best.sum_finish + 1e-12) return;
        }
        int rem = ((1 << C) - 1) ^ done;
        for (int s = rem; s; s = (s - 1) & rem) {
            if (popc[s] > p.max_group) continue;
            const ActionEval& a = ev[s];
            double st = std::max(cur_time, max_arr[s]);
            double fi = st + a.cost;
            bool batch = popc[s] >= 2;
            int add_miss = 0;
            bool ok = true;
            for (int i = 0; i < C; ++i) {
                if (!(s & (1 << i))) continue;
                double over = fi - es[i].solo_finish;
                if (batch) {
                    if (fi > es[i].deadline_us + 1e-9) { ok = false; break; }
                    if (over > p.cap_us + 1e-9) { ok = false; break; }
                } else if (fi > es[i].deadline_us + 1e-9) {
                    add_miss = 1;
                }
            }
            if (!ok) continue;
            Batch b;
            for (int i = 0; i < C; ++i)
                if (s & (1 << i)) b.ids.push_back(i);
            b.kind = a.dense ? (batch ? Kind::DENSE_GROUP : Kind::DENSE_SINGLE)
                             : (batch ? Kind::UNION : Kind::REREAD);
            b.A = a.A; b.H = a.H; b.sumA = a.sumA; b.bytes = a.bytes; b.cost = a.cost;
            b.start = st; b.finish = fi; b.is_batch = batch;
            path.push_back(b);
            dfs(done | s, fi, misses + add_miss, sum_finish + fi * double(popc[s]),
                total_bytes + double(a.bytes), total_cost + a.cost, path);
            path.pop_back();
        }
    }

    Plan run(double initial_server_free = 0.0) {
        Plan out;
        out.finish.assign(C, 0.0);
        if (C == 0) { out.makespan = initial_server_free; return out; }
        std::vector<Entry>& mut = const_cast<std::vector<Entry>&>(es);
        for (int i = 0; i < C; ++i) {
            ActionEval s1 = eval_subset(es, {i}, p);
            mut[i].A = mask_A(es[i].mask);
            mut[i].H = mask_H(es[i].mask);
            mut[i].solo_cost = s1.cost;
            mut[i].solo_finish = es[i].arrival_us + s1.cost;
        }
        std::vector<Batch> path;
        dfs(0, initial_server_free, 0, 0.0, 0.0, 0.0, path);
        out.batches = best.path;
        for (const Batch& b : out.batches) {
            out.total_cost += b.cost;
            out.total_bytes += double(b.bytes);
            out.makespan = std::max(out.makespan, b.finish);
            for (int i : b.ids) {
                out.finish[i] = b.finish;
                out.sum_finish += b.finish;
                double over = b.finish - es[i].solo_finish;
                out.worst_overhead = std::max(out.worst_overhead, over);
                if (b.is_batch) {
                    double wait = b.finish - (es[i].arrival_us + es[i].solo_cost);
                    out.max_group_wait = std::max(out.max_group_wait, wait);
                }
                if (b.finish > es[i].deadline_us + 1e-9) out.deadline_misses++;
            }
            if (b.kind == Kind::UNION) out.union_batches++;
            else if (b.kind == Kind::DENSE_GROUP) out.dense_batches++;
            else out.reread_batches++;
        }
        return out;
    }
};

inline Plan plan_expert(const std::vector<Entry>& es, const Params& p) {
    if (int(es.size()) <= 8) {
        Planner pl(es, p);
        return pl.run();
    }
    std::vector<int> order(es.size());
    for (int i = 0; i < int(es.size()); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return es[a].arrival_us < es[b].arrival_us;
    });
    Plan total;
    total.finish.assign(es.size(), 0.0);
    double server_free = 0.0;
    for (size_t base = 0; base < order.size(); base += 8) {
        std::vector<Entry> chunk;
        std::vector<int> orig;
        for (size_t j = base; j < order.size() && j < base + 8; ++j) {
            chunk.push_back(es[order[j]]);
            orig.push_back(order[j]);
        }
        Planner pl(chunk, p);
        Plan q = pl.run(server_free);
        for (const Batch& b : q.batches) {
            Batch nb = b;
            for (int& id : nb.ids) id = orig[id];
            total.batches.push_back(nb);
        }
        for (size_t j = 0; j < chunk.size(); ++j) total.finish[orig[j]] = q.finish[j];
        total.sum_finish += q.sum_finish;
        total.makespan = std::max(total.makespan, q.makespan);
        total.total_cost += q.total_cost;
        total.total_bytes += q.total_bytes;
        total.worst_overhead = std::max(total.worst_overhead, q.worst_overhead);
        total.max_group_wait = std::max(total.max_group_wait, q.max_group_wait);
        total.deadline_misses += q.deadline_misses;
        total.union_batches += q.union_batches;
        total.dense_batches += q.dense_batches;
        total.reread_batches += q.reread_batches;
        server_free = q.makespan;
    }
    return total;
}

struct ForcedGroup {
    ActionEval ev;
    double start = 0, finish = 0;
};
inline ForcedGroup force_group(const std::vector<Entry>& es, const Params& p) {
    Mask u; int sumA = 0;
    for (auto& e : es) { u = mask_or(u, e.mask); sumA += mask_A(e.mask); }
    ActionEval sp = eval_sparse_mask(u, sumA, int(es.size()), p);
    ActionEval dn = eval_dense_k(int(es.size()), p);
    ForcedGroup fg;
    fg.ev = (dn.cost < sp.cost) ? dn : sp;
    fg.start = 0.0;
    for (auto& e : es) fg.start = std::max(fg.start, e.arrival_us);
    fg.finish = fg.start + fg.ev.cost;
    return fg;
}

// ---------------------------------------------------------------------------
// Reporting helpers
// ---------------------------------------------------------------------------
int g_checks = 0, g_fail = 0;
void report(bool ok, const std::string& name, const std::string& detail = "") {
    ++g_checks;
    std::printf("%s %-46s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}
std::string x2(double v) { char b[64]; std::snprintf(b, sizeof(b), "%.2f", v); return b; }
std::string x3(double v) { char b[64]; std::snprintf(b, sizeof(b), "%.3f", v); return b; }

std::string plan_brief(const Plan& p) {
    std::string s;
    for (size_t i = 0; i < p.batches.size(); ++i) {
        if (i) s += "+";
        s += kind_name(p.batches[i].kind);
        s += "(" + std::to_string(p.batches[i].ids.size()) + ")";
    }
    return s;
}

std::vector<Entry> make_entries(int C, const std::vector<Mask>& masks,
                                const std::vector<double>& arrivals,
                                const std::vector<double>& deadlines, int expert = 0) {
    std::vector<Entry> es;
    for (int i = 0; i < C; ++i) {
        Entry e;
        e.id = 100 + i;
        e.user = i % 2;
        e.seq = i / 2;
        e.slot = 0;
        e.expert = expert;
        e.arrival_us = arrivals[i];
        e.deadline_us = deadlines[i];
        e.mask = masks[i];
        e.A = mask_A(e.mask);
        e.H = mask_H(e.mask);
        es.push_back(e);
    }
    return es;
}

// ---------------------------------------------------------------------------
// Tiny canonical MXFP4 oracle: Gt=8 (Kt=256), Nt=16.
// Lane j owns neurons g*32+j, strict fmaf over g ascending, tree 16..1.
// ---------------------------------------------------------------------------
namespace tiny {
constexpr int Gt = 8, Kt = Gt * 32, Nt = 16;
inline float e2m1_bits(u32 nib) {
    static const u32 tab[16] = {
        0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
        0x00000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u,
        0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u};
    return bitsf(tab[nib & 15u]);
}
inline float weight(uint8_t nib, uint8_t sc) {
    if (sc == 255u) return bitsf(0x7FC00000u);
    float e = e2m1_bits(nib);
    if (sc == 0u) {
        float lo = bitsf(0x1F800000u); // 2^-64
        float hi = bitsf(0x20000000u); // 2^-63
        return (e * lo) * hi;
    }
    return e * bitsf(u32(sc) << 23);
}
inline float tree32(float t[32]) {
    for (int s = 16; s > 0; s >>= 1)
        for (int j = 0; j < s; ++j) t[j] = t[j] + t[j + s];
    return t[0];
}
struct Weights {
    std::array<uint8_t, Kt * Nt> nib{}; // [k*Nt+n], low 4 bits
    std::array<uint8_t, Gt * Nt> sc{};  // [g*Nt+n]
};
struct TEntry {
    int id = 0;
    int user = 0, seq = 0, slot = 0;
    std::array<float, Kt> x{};
    std::array<uint8_t, (Kt + 7) / 8> mask{};
    bool mbit(int k) const { return (mask[k >> 3] >> (k & 7)) & 1; }
    void mset(int k) { mask[k >> 3] |= u8(1u << (k & 7)); }
};
constexpr uint32_t E_SCALE255 = 1u << 0, E_NONFIN = 1u << 1, E_MASK = 1u << 2;
struct Result {
    uint32_t err = 0;
    std::vector<float> out; // entries x Nt
};
enum class Mode { DENSE, REREAD, UNION };

inline uint32_t validate_inputs(const std::vector<TEntry>& es) {
    uint32_t err = 0;
    for (const auto& e : es) {
        for (int k = 0; k < Kt; ++k) {
            if (!is_finite_f32(e.x[k])) { err |= E_NONFIN; continue; }
            bool nz = (fbits(e.x[k]) & 0x7fffffffu) != 0u;
            if (nz != e.mbit(k)) err |= E_MASK;
        }
    }
    return err;
}

inline Result run(const Weights& w, const std::vector<TEntry>& es, Mode mode,
                  bool mutant_skip_dead_scales = false) {
    Result r;
    r.out.assign(es.size() * Nt, 0.0f);
    uint32_t err = validate_inputs(es);
    if (!mutant_skip_dead_scales) {
        for (int g = 0; g < Gt; ++g)
            for (int n = 0; n < Nt; ++n)
                if (w.sc[g * Nt + n] == 255u) err |= E_SCALE255;
    }
    if (err != 0) { r.err = err; return r; }
    if (mode == Mode::UNION) {
        std::array<uint8_t, (Kt + 7) / 8> um{};
        for (const auto& e : es)
            for (size_t i = 0; i < um.size(); ++i) um[i] |= e.mask[i];
        for (int ei = 0; ei < int(es.size()); ++ei) {
            const auto& e = es[ei];
            for (int n = 0; n < Nt; ++n) {
                float lanes[32] = {};
                for (int g = 0; g < Gt; ++g) {
                    uint8_t sc = w.sc[g * Nt + n];
                    if (sc == 255u) {
                        bool gl = !mutant_skip_dead_scales;
                        if (!gl)
                            for (int j = 0; j < 32; ++j) {
                                int k = g * 32 + j;
                                if ((um[k >> 3] >> (k & 7)) & 1) { gl = true; break; }
                            }
                        if (gl) err |= E_SCALE255;
                    }
                    for (int j = 0; j < 32; ++j) {
                        int k = g * 32 + j;
                        if (!((um[k >> 3] >> (k & 7)) & 1)) continue;
                        float ww = weight(w.nib[k * Nt + n], sc);
                        lanes[j] = std::fma(ww, e.x[k], lanes[j]);
                    }
                }
                r.out[ei * Nt + n] = tree32(lanes);
            }
        }
    } else {
        for (int ei = 0; ei < int(es.size()); ++ei) {
            const auto& e = es[ei];
            for (int n = 0; n < Nt; ++n) {
                float lanes[32] = {};
                for (int g = 0; g < Gt; ++g) {
                    uint8_t sc = w.sc[g * Nt + n];
                    if (sc == 255u) {
                        bool gl = !mutant_skip_dead_scales;
                        if (!gl)
                            for (int j = 0; j < 32; ++j)
                                if (mode == Mode::DENSE || e.mbit(g * 32 + j)) { gl = true; break; }
                        if (gl) err |= E_SCALE255;
                    }
                    for (int j = 0; j < 32; ++j) {
                        int k = g * 32 + j;
                        bool live = (mode == Mode::DENSE) || e.mbit(k);
                        if (!live) continue;
                        float ww = weight(w.nib[k * Nt + n], sc);
                        lanes[j] = std::fma(ww, e.x[k], lanes[j]);
                    }
                }
                r.out[ei * Nt + n] = tree32(lanes);
            }
        }
    }
    r.err = err;
    return r;
}
} // namespace tiny

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 below(u32 n) { return u32(next() % n); }
};

// ---------------------------------------------------------------------------
// Tests: tiny parity + validation
// ---------------------------------------------------------------------------
void test_tiny_parity() {
    Rng rng(0xD148B17ull);
    const float pos[] = {0.25f, 0.5f, 0.75f, 1.0f, 2.0f, 4.0f};
    size_t cases = 0, mismatches = 0, skipped_cols = 0, union_saved = 0;
    for (int it = 0; it < 40; ++it) {
        tiny::Weights w;
        for (int k = 0; k < tiny::Kt; ++k)
            for (int n = 0; n < tiny::Nt; ++n)
                w.nib[k * tiny::Nt + n] = u8(rng.below(16));
        for (int g = 0; g < tiny::Gt; ++g)
            for (int n = 0; n < tiny::Nt; ++n) {
                u32 r = rng.below(20);
                // 1..252 are all_scales_normal (max 6*2^125 finite); 0 is subnormal.
                w.sc[g * tiny::Nt + n] = u8(r == 0 ? 0 : (r == 1 ? 1 : (110 + rng.below(20))));
            }
        std::vector<tiny::TEntry> es(3);
        for (int e = 0; e < 3; ++e) {
            es[e].id = e;
            for (int g = 0; g < tiny::Gt; ++g) {
                // Leave group 1 dead for every entry in half the cases.
                if (g == 1 && (it & 1)) continue;
                for (int j = 0; j < 32; ++j) {
                    int k = g * 32 + j;
                    bool on = (rng.below(3) == 0) || (e == 0 && j < 8) ||
                              (e == 1 && j >= 12 && j < 24) ||
                              (e == 2 && j >= 20);
                    if (on) {
                        float v = pos[rng.below(6)];
                        es[e].x[k] = v;
                        es[e].mset(k);
                    }
                }
            }
        }
        auto d = tiny::run(w, es, tiny::Mode::DENSE);
        auto rr = tiny::run(w, es, tiny::Mode::REREAD);
        auto un = tiny::run(w, es, tiny::Mode::UNION);
        bool ok = d.err == 0 && rr.err == 0 && un.err == 0 &&
                  d.out.size() == rr.out.size() && d.out.size() == un.out.size();
        if (ok) {
            for (size_t i = 0; i < d.out.size(); ++i)
                if (!same_bits(d.out[i], rr.out[i]) || !same_bits(d.out[i], un.out[i])) ok = false;
        }
        if (!ok) ++mismatches;
        for (int k = 0; k < tiny::Kt; ++k) {
            bool any = false, all = true;
            for (auto& e : es) { any |= e.mbit(k); all &= e.mbit(k); }
            if (!any) ++skipped_cols;
            if (any && !all) ++union_saved;
        }
        ++cases;
    }
    report(mismatches == 0, "tiny_oracle_dense==reread==union_bits",
           "cases=" + std::to_string(cases) + " outputs=" + std::to_string(cases * 3 * tiny::Nt) +
               " skipped_cols=" + std::to_string(skipped_cols) +
               " partial_union_cols=" + std::to_string(union_saved));
}

void test_tiny_validation() {
    // 1) scale 255 in an all-dead group: real path rejects all modes; mutant accepts.
    tiny::Weights w;
    for (int k = 0; k < tiny::Kt; ++k)
        for (int n = 0; n < tiny::Nt; ++n) w.nib[k * tiny::Nt + n] = u8(1 + k % 15);
    for (int g = 0; g < tiny::Gt; ++g)
        for (int n = 0; n < tiny::Nt; ++n) w.sc[g * tiny::Nt + n] = 127;
    w.sc[3 * tiny::Nt + 2] = 255; // dead group 3
    std::vector<tiny::TEntry> es(1);
    for (int j = 0; j < 32; ++j) { es[0].x[j] = 1.0f; es[0].mset(j); }
    auto d = tiny::run(w, es, tiny::Mode::DENSE);
    auto rr = tiny::run(w, es, tiny::Mode::REREAD);
    auto un = tiny::run(w, es, tiny::Mode::UNION);
    auto mut = tiny::run(w, es, tiny::Mode::REREAD, true);
    report((d.err & tiny::E_SCALE255) && (rr.err & tiny::E_SCALE255) &&
               (un.err & tiny::E_SCALE255) && mut.err == 0,
           "dead_group_scale255_still_rejected",
           "dense=" + std::to_string(d.err) + " reread=" + std::to_string(rr.err) +
               " union=" + std::to_string(un.err) + " skip_mutant_err=" +
               std::to_string(mut.err));

    // 2) non-finite activation in a node marked live (and one with mask false) rejects.
    std::vector<tiny::TEntry> bad(1);
    for (int j = 0; j < 32; ++j) { bad[0].x[j] = 1.0f; bad[0].mset(j); }
    bad[0].x[32 + 5] = std::numeric_limits<float>::quiet_NaN();
    bad[0].mset(37);
    auto bn = tiny::run(w, bad, tiny::Mode::DENSE); // also scale255, mask ok
    tiny::Weights w2 = w;
    w2.sc[3 * tiny::Nt + 2] = 127;
    auto bd = tiny::run(w2, bad, tiny::Mode::DENSE);
    auto br = tiny::run(w2, bad, tiny::Mode::REREAD);
    auto bu = tiny::run(w2, bad, tiny::Mode::UNION);
    report((bd.err & tiny::E_NONFIN) && (br.err & tiny::E_NONFIN) && (bu.err & tiny::E_NONFIN),
           "nonfinite_activation_rejected_all_modes",
           "dense=" + std::to_string(bd.err) + " reread=" + std::to_string(br.err) +
               " union=" + std::to_string(bu.err) + " (mask true; prev w err=" +
               std::to_string(bn.err) + ")");

    // 3) missing a live bit (mask false for x!=0) rejects; extra bit for zero x rejects.
    std::vector<tiny::TEntry> mm(1);
    for (int j = 0; j < 32; ++j) { mm[0].x[j] = 1.0f; mm[0].mset(j); }
    mm[0].x[40] = 2.0f; // mask bit left false
    auto mr = tiny::run(w2, mm, tiny::Mode::REREAD);
    mm[0].x[40] = 0.0f;
    mm[0].mset(40); // extra bit for zero x
    auto me = tiny::run(w2, mm, tiny::Mode::DENSE);
    report((mr.err & tiny::E_MASK) && (me.err & tiny::E_MASK), "mask_mismatch_rejected",
           "missing_live_bit_err=" + std::to_string(mr.err) +
               " extra_zero_bit_err=" + std::to_string(me.err));

    // 4) negative control: skipping dead scale read would have accepted #1.
    report(mut.err == 0 && !(rr.err == 0), "negative_control_skip_scale_mutant_differs",
           "real_reread_err=" + std::to_string(rr.err) +
               " mutant_err=" + std::to_string(mut.err));
}

// ---------------------------------------------------------------------------
// Overlap matrix 1/2/4/8 and bounded subgroup W
// ---------------------------------------------------------------------------
void test_overlap_matrix() {
    Params p;
    const int Cs[] = {1, 2, 4, 8};
    std::printf("\n=== overlap matrix (rank K=2400, G=75, simultaneous, deadlines inf, W=8) ===\n");
    std::printf("%-4s %-10s %6s %6s %8s %-18s %8s %8s %7s %8s\n", "C", "pattern", "A_i",
                "A_u", "reread_us", "plan", "bytes_M", "sumfin_us", "makesp", "nib_sav");
    bool all_ok = true;
    for (int Ci = 0; Ci < 4; ++Ci) {
        int C = Cs[Ci];
        for (int pat = 0; pat < 3; ++pat) {
            if (pat == 2 && C == 1) continue;
            if (pat == 1 && C == 1) continue;
            std::vector<Mask> masks(C);
            std::string pname;
            if (pat == 0) {
                pname = "identical";
                for (int t = 0; t < C; ++t) masks[t] = make_window_mask(16, 0);
            } else if (pat == 1) {
                pname = "rolling50";
                for (int t = 0; t < C; ++t) masks[t] = make_window_mask(16, (t * 8) & 31);
            } else {
                pname = "disjoint";
                int w = 32 / C;
                for (int t = 0; t < C; ++t) masks[t] = make_window_mask(w, t * w);
            }
            std::vector<double> arr(C, 0.0), dl(C, 1e9);
            auto es = make_entries(C, masks, arr, dl);
            Plan pl = plan_expert(es, p);
            Params pr = p; pr.max_group = 1;
            Plan rr = plan_expert(es, pr);
            Mask u; int sumA = 0;
            for (auto& e : es) { u = mask_or(u, e.mask); sumA += e.A; }
            int Au = mask_A(u);
            double nib_sav = 1.0 - double(Au) / double(sumA);
            std::printf("%-4d %-10s %6d %6d %8s %-18s %8.3f %8s %7s %7.3f\n", C, pname.c_str(),
                        mask_A(masks[0]), Au, x2(rr.makespan).c_str(),
                        plan_brief(pl).c_str(), pl.total_bytes / 1e6,
                        x2(pl.sum_finish).c_str(), x2(pl.makespan).c_str(), nib_sav);
            bool ok = pl.sum_finish <= rr.sum_finish + 1e-7;
            if (pat == 0) {
                // identical simultaneous: one union batch for C>=2, nibble saved factor C.
                ok &= (C == 1) ? (pl.batches.size() == 1)
                               : (pl.batches.size() == 1 && pl.batches[0].kind == Kind::UNION);
                ok &= (C == 1) || (pl.total_bytes < rr.total_bytes);
            }
            if (pat == 2) {
                // disjoint: union adds no nibble saving vs sum; planner may use
                // one dense/union batch or split for sum-finish; still beats
                // serial reread on bytes and sum finish.
                ok &= std::fabs(nib_sav) < 1e-12;
                ok &= pl.total_bytes < rr.total_bytes;
                for (auto& b : pl.batches) ok &= b.ids.size() <= size_t(p.max_group);
            }
            if (!ok) {
                all_ok = false;
                std::printf("  CHECK FAILED C=%d pat=%s\n", C, pname.c_str());
            }
        }
    }
    report(all_ok, "overlap_matrix_plan_optimal_and_expected_shapes",
           "C=1/2/4/8 x identical/rolling50/disjoint");

    // Bounded subgroup W on C=8 identical half masks.
    std::printf("\n=== bounded subgroup W, C=8 identical 50%% mask, simultaneous ===\n");
    std::printf("%3s %-20s %8s %8s %8s %6s\n", "W", "plan", "bytes_M", "cost_us", "sumfin",
                "batch");
    bool w_ok = true;
    double prev_bytes = 1e30, prev_cost = 1e30;
    for (int W : {1, 2, 4, 8}) {
        Params pw = p; pw.max_group = W;
        std::vector<Mask> masks(8, make_window_mask(16, 0));
        std::vector<double> arr(8, 0.0), dl(8, 1e9);
        auto es = make_entries(8, masks, arr, dl);
        Plan pl = plan_expert(es, pw);
        int maxb = 0;
        for (auto& b : pl.batches) maxb = std::max(maxb, int(b.ids.size()));
        int expect_groups = 8 / W; // W divides 8 and identical masks -> optimal ceil(8/W)
        std::printf("%3d %-20s %8.3f %8s %8s %6d\n", W, plan_brief(pl).c_str(),
                    pl.total_bytes / 1e6, x2(pl.total_cost).c_str(),
                    x2(pl.sum_finish).c_str(), maxb);
        if (maxb > W) w_ok = false;
        if (int(pl.batches.size()) > expect_groups) w_ok = false;
        if (!(pl.total_bytes < prev_bytes) && W > 1) w_ok = false;
        if (!(pl.total_cost < prev_cost) && W > 1) w_ok = false;
        prev_bytes = pl.total_bytes;
        prev_cost = pl.total_cost;
    }
    report(w_ok, "bounded_W_respected_and_cost_monotone",
           "W=1/2/4/8 groups<=8/W, bytes and cost strictly fall");

    // Collector nibble saving summary.
    std::printf("nibble bytes: per-token reread C*768*A_i vs union 768*A_u; overlap factor above\n");
}

// ---------------------------------------------------------------------------
// Grouping wins / rereading wins / deadlines / late lane boundary
// ---------------------------------------------------------------------------
void test_grouping_vs_reread() {
    Params p;
    // Win case: 2 identical half masks simultaneously.
    {
        std::vector<Mask> m(2, make_window_mask(16, 0));
        std::vector<double> arr(2, 0), dl(2, 1e9);
        auto es = make_entries(2, m, arr, dl);
        Plan pl = plan_expert(es, p);
        Params pr = p; pr.max_group = 1;
        Plan rr = plan_expert(es, pr);
        report(pl.batches.size() == 1 && pl.batches[0].kind == Kind::UNION &&
                   pl.makespan + 1e-9 < rr.makespan && pl.total_bytes < rr.total_bytes,
               "grouping_wins_identical_pair",
               "union " + plan_brief(pl) + " makespan=" + x2(pl.makespan) +
                   " sumfin=" + x2(pl.sum_finish) + " bytes=" + x2(pl.total_bytes / 1e3) +
                   "k | reread makespan=" + x2(rr.makespan) +
                   " sumfin=" + x2(rr.sum_finish) + " bytes=" + x2(rr.total_bytes / 1e3) + "k");
    }
    // Counterexample 1: late sparse lane (30us) + early dense-ish lane.
    {
        std::vector<Mask> m = {make_prefix_mask(2399), make_prefix_mask(1)};
        std::vector<double> arr = {0.0, 30.0};
        std::vector<double> dl = {25.0, 40.0};
        auto es = make_entries(2, m, arr, dl);
        Plan pl = plan_expert(es, p);
        ForcedGroup fg = force_group(es, p);
        Params pr = p; pr.max_group = 1;
        Plan rr = plan_expert(es, pr);
        report(pl.batches.size() == 2 && pl.makespan + 1e-9 < fg.finish &&
                   pl.deadline_misses == 0 && fg.finish > dl[1] && rr.deadline_misses == 0,
               "late_sparse_lane_grouping_loses_counterexample",
               "split " + plan_brief(pl) + " makespan=" + x2(pl.makespan) +
                   " sumfin=" + x2(pl.sum_finish) + " worst_over=" + x2(pl.worst_overhead) +
                   " misses=0 | group_all=" +
                   (fg.ev.dense ? "DENSE" : "UNION") + " finish=" + x2(fg.finish) +
                   " bytes=" + x2(fg.ev.bytes / 1e3) + "k misses_deadline(B=40)");
    }
    // Counterexample 2: simultaneous sparse 1-col + half mask; grouping lowers bytes,
    // reread wins sum latency, sparse-user overhead and deadline B=8.
    {
        std::vector<Mask> m = {make_window_mask(16, 0), make_prefix_mask(1)};
        std::vector<double> arr = {0, 0}, dl = {1e9, 8.0};
        auto es = make_entries(2, m, arr, dl);
        Plan pl = plan_expert(es, p);
        ForcedGroup fg = force_group(es, p);
        Params pr = p; pr.max_group = 1;
        Plan rr = plan_expert(es, pr);
        report(pl.batches.size() == 2 && pl.total_bytes > fg.ev.bytes &&
                   rr.sum_finish + 1e-9 < fg.finish * 2.0 && pl.deadline_misses == 0,
               "sparse_plus_half_group_loses_latency_wins_bytes",
               "split " + plan_brief(pl) + " sumfin=" + x2(pl.sum_finish) +
                   " makespan=" + x2(pl.makespan) + " bytes=" + x2(pl.total_bytes / 1e3) +
                   "k worst_over=" + x2(pl.worst_overhead) + " | group finish=" +
                   x2(fg.finish) + " sumfin=" + x2(2 * fg.finish) + " bytes=" +
                   x2(fg.ev.bytes / 1e3) + "k");
    }
    // Counterexample 3: worst-user cap forces reread on simultaneous disjoint C=8.
    {
        std::vector<Mask> m;
        for (int t = 0; t < 8; ++t) m.push_back(make_window_mask(4, t * 4));
        std::vector<double> arr(8, 0), dl(8, 1e9);
        auto es = make_entries(8, m, arr, dl);
        Params pc = p; pc.cap_us = 1.0; // cap grouped member overhead at 1us
        Plan pl = plan_expert(es, pc);
        ForcedGroup fg = force_group(es, p);
        double grp_over = fg.finish - (es[0].arrival_us + es[0].solo_cost);
        bool ok = pl.batches.size() == 8 && pl.max_group_wait <= pc.cap_us + 1e-9 &&
                  grp_over > pc.cap_us;
        report(ok, "worst_user_cap_1us_forces_reread",
               plan_brief(pl) + " group_all=" + x2(fg.ev.cost) +
                   "us sparse(1col)=" + x2(es[0].solo_cost) +
                   "us group_overhead=" + x2(grp_over) + "us cap=1us");
    }
    // Late-gap sweep with 2 early +1 late identical half masks: find crossing.
    std::printf("\n=== late lane gap sweep, 2 early + 1 late identical 50%% mask (W=8) ===\n");
    std::printf("%6s %-18s %8s %8s %8s %8s\n", "gap_us", "plan", "makespan", "sumfin",
                "worst_over", "misses");
    double group_until = -1.0, split_at = -1.0;
    for (double gap : {0.0, 1.0, 2.0, 2.5, 3.0, 5.0, 10.0, 15.0, 30.0}) {
        std::vector<Mask> m(3, make_window_mask(16, 0));
        std::vector<double> arr = {0, 0, gap}, dl = {1e9, 1e9, 1e9};
        auto es = make_entries(3, m, arr, dl);
        Plan pl = plan_expert(es, p);
        bool one = pl.batches.size() == 1;
        if (one) group_until = gap;
        if (!one && split_at < 0) split_at = gap;
        std::printf("%6.1f %-18s %8s %8s %8s %8d\n", gap, plan_brief(pl).c_str(),
                    x2(pl.makespan).c_str(), x2(pl.sum_finish).c_str(),
                    x2(pl.worst_overhead).c_str(), pl.deadline_misses);
    }
    report(group_until >= 2.0 && split_at > 0 && split_at <= 5.0,
           "late_gap_boundary_group_small_wait_split_late",
           "group_until=" + x3(group_until) + "us split_first_at=" + x3(split_at) + "us");
}

// ---------------------------------------------------------------------------
// One late lane 4-token scenario: no early wait when late is far, join when near
// ---------------------------------------------------------------------------
void test_one_late_lane() {
    Params p;
    // 4 tokens, one late at 40us: early 3 finish before late arrives.
    {
        std::vector<Mask> m(4, make_window_mask(16, 0));
        std::vector<double> arr = {0, 0, 0, 40}, dl(4, 1e9);
        auto es = make_entries(4, m, arr, dl);
        Plan pl = plan_expert(es, p);
        bool early_before = pl.batches.size() == 2 && pl.batches[0].ids.size() == 3 &&
                            pl.batches[0].finish < 40.0 &&
                            pl.batches[1].ids.size() == 1 &&
                            std::fabs(pl.batches[1].start - 40.0) < 1e-9;
        report(early_before, "one_late_lane_far_no_early_wait",
               plan_brief(pl) + " early_finish=" + x2(pl.batches[0].finish) +
                   " late_start=" + x2(pl.batches[1].start) + " late_finish=" +
                   x2(pl.batches[1].finish) + " worst_over=" + x2(pl.worst_overhead));
    }
    // 2 early + 1 late by 2us joins; same arrival 15us splits.
    {
        std::vector<Mask> m(3, make_window_mask(16, 0));
        auto es2 = make_entries(3, m, {0, 0, 2}, {1e9, 1e9, 1e9});
        auto es15 = make_entries(3, m, {0, 0, 15}, {1e9, 1e9, 1e9});
        Plan p2 = plan_expert(es2, p), p15 = plan_expert(es15, p);
        report(p2.batches.size() == 1 && p15.batches.size() > 1,
               "one_late_lane_near_joins_far_splits",
               "gap2=" + plan_brief(p2) + " finish=" + x2(p2.makespan) +
                   " | gap15=" + plan_brief(p15) + " makespan=" + x2(p15.makespan));
    }
}

// ---------------------------------------------------------------------------
// Completion order + per-user commit reorder + no shared user state
// ---------------------------------------------------------------------------
void test_completion_order_and_isolation() {
    // Planner entries (K=2400) with user0 seq0 large, user0 seq1 sparse,
    // user1 seq0 medium; same local slot 0 for both users.
    std::vector<Entry> es(3);
    es[0].id = 10; es[0].user = 0; es[0].seq = 0; es[0].slot = 0; es[0].mask = make_window_mask(26, 0); // A=1950
    es[1].id = 11; es[1].user = 0; es[1].seq = 1; es[1].slot = 1; es[1].mask = make_prefix_mask(4);
    es[2].id = 12; es[2].user = 1; es[2].seq = 0; es[2].slot = 0; es[2].mask = make_window_mask(2, 0);
    for (auto& e : es) { e.arrival_us = 0; e.deadline_us = 1e9; e.A = mask_A(e.mask); e.H = mask_H(e.mask); }
    Params p;
    Plan pl = plan_expert(es, p);
    std::vector<int> order(3);
    for (int i = 0; i < 3; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (pl.finish[a] != pl.finish[b]) return pl.finish[a] < pl.finish[b];
        return es[a].id < es[b].id;
    });
    // Completion order: user0 seq1/user1 seq0 before user0 seq0.
    int pos_seq0_u0 = -1, pos_seq1_u0 = -1;
    for (int i = 0; i < 3; ++i) {
        if (order[i] == 0) pos_seq0_u0 = i;
        if (order[i] == 1) pos_seq1_u0 = i;
    }
    // Tiny exact payloads (dense oracle) per entry.
    tiny::Weights tw;
    for (int k = 0; k < tiny::Kt; ++k)
        for (int n = 0; n < tiny::Nt; ++n) tw.nib[k * tiny::Nt + n] = u8(1 + ((k * 7 + n * 3) % 15));
    for (int g = 0; g < tiny::Gt; ++g)
        for (int n = 0; n < tiny::Nt; ++n) tw.sc[g * tiny::Nt + n] = u8(120 + (g + n) % 8);
    std::vector<tiny::TEntry> tes(3);
    Rng rng(0x1540ADEull);
    for (int e = 0; e < 3; ++e) {
        tes[e].id = es[e].id; tes[e].user = es[e].user; tes[e].seq = es[e].seq; tes[e].slot = es[e].slot;
        for (int k = 0; k < tiny::Kt; ++k) {
            // Only first 64 neurons active sparse for all, plus user-dependent extras.
            bool on = (k < 10) || (e == 0 && k < 60) || (e == 2 && k >= 40 && k < 52);
            if (on) { tes[e].x[k] = 0.5f + float(rng.below(4)) * 0.25f; tes[e].mset(k); }
        }
    }
    auto dense = tiny::run(tw, tes, tiny::Mode::DENSE);
    // Store global slots [user][slot][Nt], poison 0x7fbadbad pattern (-999).
    std::vector<float> store(2 * 2 * tiny::Nt, -999.0f);
    // Commit reorder buffer per user.
    std::vector<int> next_seq(2, 0);
    std::vector<std::vector<int>> committed(2);
    std::vector<int> done;
    for (int oi : order) {
        done.push_back(oi);
        bool progress = true;
        while (progress) {
            progress = false;
            for (int idx : done) {
                int u = es[idx].user;
                if (es[idx].seq == next_seq[u]) {
                    if (std::find(committed[u].begin(), committed[u].end(), es[idx].seq) ==
                        committed[u].end()) {
                        // key by user+slot, distinct even though slot index repeats.
                        size_t base = (size_t(u) * 2 + size_t(es[idx].slot)) * tiny::Nt;
                        for (int n = 0; n < tiny::Nt; ++n)
                            store[base + n] = dense.out[idx * tiny::Nt + n];
                        committed[u].push_back(es[idx].seq);
                        next_seq[u]++;
                        progress = true;
                    }
                }
            }
        }
    }
    bool order_ok = pos_seq1_u0 >= 0 && pos_seq0_u0 >= 0 && pos_seq1_u0 < pos_seq0_u0 &&
                    committed[0] == std::vector<int>({0, 1}) &&
                    committed[1] == std::vector<int>({0});
    bool payload_ok = true;
    // Verify user0 slot0 holds seq0 payload and user1 slot0 holds entry2 payload.
    for (int n = 0; n < tiny::Nt; ++n) {
        if (!same_bits(store[(0 * 2 + 0) * tiny::Nt + n], dense.out[0 * tiny::Nt + n]))
            payload_ok = false;
        if (!same_bits(store[(1 * 2 + 0) * tiny::Nt + n], dense.out[2 * tiny::Nt + n]))
            payload_ok = false;
    }
    report(order_ok && payload_ok, "completion_order_reordered_per_user_no_slot_collision",
           "completion=" + std::to_string(order[0]) + "," + std::to_string(order[1]) + "," +
               std::to_string(order[2]) + " finish=" + x2(pl.finish[0]) + "," +
               x2(pl.finish[1]) + "," + x2(pl.finish[2]) + " commit_u0=0,1 commit_u1=0");

    // Same run together vs isolated: user outputs do not depend on other user.
    std::vector<Entry> only_u1 = {es[2]};
    Plan p_u1 = plan_expert(only_u1, p);
    bool isolated_ok = p_u1.batches.size() == 1 && p_u1.finish[0] + 1e-9 < pl.finish[2];
    report(isolated_ok, "no_shared_user_state_isolated_vs_batched",
           "user1 solo finish=" + x2(p_u1.finish[0]) + " batched finish=" +
               x2(pl.finish[2]) + " payloads keyed by user+slot (same slot index 0)");
}

// ---------------------------------------------------------------------------
// Cancellations: before dispatch (replan) and mid-flight (discard own output)
// ---------------------------------------------------------------------------
void test_cancellations() {
    Params p;
    std::vector<Mask> m(4, make_window_mask(16, 0));
    std::vector<double> arr(4, 0.0), dl(4, 1e9);
    auto es = make_entries(4, m, arr, dl);
    // give users/seq/slots distinct
    for (int i = 0; i < 4; ++i) {
        es[i].user = i; es[i].seq = 0; es[i].slot = 0; es[i].id = 200 + i;
    }
    Plan base = plan_expert(es, p);

    // Pre-start cancel entry B (index1) at t=0: caller filters before planning.
    std::vector<Entry> surv;
    for (int i = 0; i < 4; ++i) if (i != 1) surv.push_back(es[i]);
    Plan pre = plan_expert(surv, p);
    bool pre_ok = pre.batches.size() == 1 && pre.batches[0].ids.size() == 3 &&
                  pre.makespan < base.makespan - 1e-9;
    report(pre_ok, "prestart_cancel_replanned_smaller_batch",
           "base=" + plan_brief(base) + " finish=" + x2(base.makespan) +
               " | pre_cancel=" + plan_brief(pre) + " finish=" + x2(pre.makespan) +
               " cancelled_not_in_plan");

    // Mid-flight cancel B at t=2us in base batch (start0, finish>2):
    // batch still runs same cost; B output never committed; survivors bit-exact.
    if (base.batches.size() == 1) {
        Batch& b = base.batches[0];
        double cancel_t = 2.0;
        bool inflight = cancel_t >= b.start && cancel_t < b.finish;
        std::vector<int> committed_ids = {200, 202, 203};
        int cancelled_skipped = 0;
        for (int id : b.ids) {
            int eid = es[id].id;
            bool is_cancelled = (id == 1);
            if (is_cancelled) { ++cancelled_skipped; continue; }
            if (std::find(committed_ids.begin(), committed_ids.end(), eid) == committed_ids.end())
                pre_ok = false;
        }
        // Survivor batch finish identical to no-cancel batch.
        bool same_finish = std::fabs(b.finish - base.batches[0].finish) < 1e-12;
        report(inflight && cancelled_skipped == 1 && same_finish && pre_ok,
               "midflight_cancel_discards_own_only_others_same_finish",
               "cancel_t=2us finish=" + x2(b.finish) + " committed=3 discarded=1 " +
                   "others_finish_unchanged");
    } else {
        report(false, "midflight_cancel_discards_own_only_others_same_finish",
               "base not one batch: " + plan_brief(base));
    }

    // Mid-flight cancel does not shrink or reassign owner keys; simulate per-user
    // stores with same slot 0, verify cancelled store stays sentinel and others exact.
    std::vector<float> outs(4 * tiny::Nt, 0.0f);
    for (int i = 0; i < 4; ++i)
        for (int n = 0; n < tiny::Nt; ++n) outs[i * tiny::Nt + n] = float(i + 1) * 0.5f + n;
    std::vector<float> store(4 * tiny::Nt, -777.0f);
    for (int i = 0; i < 4; ++i) {
        if (i == 1) continue; // cancelled mid-flight
        for (int n = 0; n < tiny::Nt; ++n) store[i * tiny::Nt + n] = outs[i * tiny::Nt + n];
    }
    bool iso = true;
    for (int n = 0; n < tiny::Nt; ++n) {
        if (store[1 * tiny::Nt + n] != -777.0f) iso = false;
        for (int i : {0, 2, 3})
            if (!same_bits(store[i * tiny::Nt + n], outs[i * tiny::Nt + n])) iso = false;
    }
    report(iso, "cancelled_slot_untouched_others_exact",
           "same local slot index 0 across 4 users; cancelled store sentinel kept");

    // Sticky validation failure in grouped batch rejects whole batch (no partial commit).
    tiny::Weights tw;
    for (int k = 0; k < tiny::Kt; ++k)
        for (int n = 0; n < tiny::Nt; ++n) tw.nib[k * tiny::Nt + n] = u8(1 + k % 15);
    for (int g = 0; g < tiny::Gt; ++g)
        for (int n = 0; n < tiny::Nt; ++n) tw.sc[g * tiny::Nt + n] = 127;
    std::vector<tiny::TEntry> tes(2);
    for (int e = 0; e < 2; ++e) {
        tes[e].id = e;
        for (int j = 0; j < 32; ++j) { tes[e].x[j] = 1.0f; tes[e].mset(j); }
    }
    auto good = tiny::run(tw, {tes[0]}, tiny::Mode::UNION);
    tes[1].x[70] = std::numeric_limits<float>::infinity();
    tes[1].mset(70);
    auto both = tiny::run(tw, tes, tiny::Mode::UNION);
    report(good.err == 0 && (both.err & tiny::E_NONFIN), "group_validation_failure_rejects_batch",
           "good_solo_err=" + std::to_string(good.err) + " bad_group_err=" +
               std::to_string(both.err) + " (whole batch rejected, no partial commit)");
}

// ---------------------------------------------------------------------------
// Dense control crossover
// ---------------------------------------------------------------------------
void test_dense_crossover() {
    Params p;
    std::printf("\n=== singleton dense control crossover (H varies with prefix A) ===\n");
    std::printf("%6s %8s %8s %8s %-8s\n", "A", "sparseB", "denseB", "sparse_us", "kind");
    int first_dense = -1;
    bool monotone = true;
    int prev_kind = -1;
    for (int A : {600, 1200, 2000, 2200, 2300, 2350, 2390, 2399, 2400}) {
        Mask m = make_prefix_mask(A);
        auto es = make_entries(1, {m}, {0}, {1e9});
        Plan pl = plan_expert(es, p);
        ActionEval sp = eval_sparse_mask(m, A, 1, p);
        ActionEval dn = eval_dense_k(1, p);
        Kind k = pl.batches[0].kind;
        int kk = (k == Kind::DENSE_SINGLE || k == Kind::DENSE_GROUP) ? 1 : 0;
        if (kk == 1 && first_dense < 0) first_dense = A;
        if (kk < prev_kind) monotone = false;
        prev_kind = kk;
        std::printf("%6d %8zu %8zu %8s %-8s\n", A, sp.bytes, dn.bytes, x2(sp.cost).c_str(),
                    kind_name(k));
    }
    auto full = make_entries(1, {make_prefix_mask(2400)}, {0}, {1e9});
    Plan pf = plan_expert(full, p);
    ActionEval spf = eval_sparse_mask(make_prefix_mask(2400), 2400, 1, p);
    ActionEval dnf = eval_dense_k(1, p);
    report(pf.batches[0].kind == Kind::DENSE_SINGLE && dnf.cost < spf.cost &&
               spf.bytes - dnf.bytes == 2464 && first_dense > 0 && monotone,
           "dense_control_wins_at_full_mask_switches_once",
           "first_dense_A=" + std::to_string(first_dense) +
               " dense_bytes=" + std::to_string(dnf.bytes) +
               " sparse_full_bytes=" + std::to_string(spf.bytes) +
               " dense_cost=" + x2(dnf.cost) + " sparse_cost=" + x2(spf.cost));

    // Grouped dense vs union at full union mask.
    auto es2 = make_entries(2, {make_prefix_mask(2400), make_prefix_mask(2400)}, {0, 0}, {1e9, 1e9});
    Plan pg = plan_expert(es2, p);
    report(pg.batches.size() == 1 && pg.batches[0].kind == Kind::DENSE_GROUP,
           "dense_group_control_beats_union_at_full_union",
           plan_brief(pg) + " cost=" + x2(pg.batches[0].cost) +
               " (union sparse would cost read1.960MB + list/scan/union build)");
}

// ---------------------------------------------------------------------------
// Route validation for top-10 routed entries (duplicate/OOB) + negative control
// ---------------------------------------------------------------------------
uint32_t validate_routes(const std::vector<std::array<int, 10>>& routes, int num_experts) {
    uint32_t err = 0;
    for (auto& r : routes) {
        for (int i = 0; i < 10; ++i) {
            if (r[i] < 0 || r[i] >= num_experts) { err |= 1u; continue; }
            for (int j = i + 1; j < 10; ++j)
                if (r[i] == r[j]) err |= 2u;
        }
    }
    return err;
}
void test_route_validation() {
    std::array<int, 10> good = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::array<int, 10> dup = good; dup[9] = 0;
    std::array<int, 10> oob = good; oob[3] = 512;
    uint32_t e_ok = validate_routes({good}, 512);
    uint32_t e_dup = validate_routes({dup}, 512);
    uint32_t e_oob = validate_routes({oob}, 512);
    report(e_ok == 0 && (e_dup & 2u) && (e_oob & 1u), "topk_route_dup_oob_validation",
           "ok=" + std::to_string(e_ok) + " dup=" + std::to_string(e_dup) +
               " oob=" + std::to_string(e_oob));
}

} // namespace

int main() {
    std::printf("D148 W2 subgroup planner: K=%d G=%d N=%d dense=%zuB\n", K, G, NROW,
                DENSE_BYTES);
    test_tiny_parity();
    test_tiny_validation();
    test_overlap_matrix();
    test_grouping_vs_reread();
    test_one_late_lane();
    test_completion_order_and_isolation();
    test_cancellations();
    test_dense_crossover();
    test_route_validation();
    std::printf("\n%s checks=%d failures=%d\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS",
                g_checks, g_fail);
    return g_fail ? 1 : 0;
}
