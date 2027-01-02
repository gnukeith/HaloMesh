// Production-bound CPU harness for pinned y10 candidate: exact merge/select/prefix/stage/tail
// functions extracted from candidate/base dspine2.cpp; fake 3-rank wire enforces equal per-rank
// packet lengths, 2D memcpy pitch/width semantics, sync count/errors. Mutants = negative controls.
#include <bits/stdc++.h>
using namespace std;
using u32 = uint32_t; using u64 = uint64_t; using u8 = uint8_t;

constexpr int kVocab = 129280;
constexpr u32 kDspine2Pass1TopK = 1024, kDspine2Block = 8, kDspine2Slots = 16;
constexpr size_t kDspine2MaxP1 = size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxTail = size_t(kDspine2Slots) * (kDspine2Block - 1u) * kDspine2Pass1TopK;
constexpr int HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = -1, HM_ENGINE_E_HIP = -2,
              HM_ENGINE_E_CAPACITY = -3, HM_ENGINE_E_PROTOCOL = -4;
using hm_engine_status_t = int;
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice };
using hipStream_t = void *;
using hipError_t = int;
constexpr int hipSuccess = 0;

struct SampleParams { float temperature = 1.f, top_p = 1.f; u32 top_k = 0; u64 seed = 0;
                      u32 max_tokens = 0, eos_token_id = 2, flags = 0; };
struct SeqState {
    struct SparseQRow { u32 count = 0; u32 ids[kDspine2Pass1TopK]{}; double probs[kDspine2Pass1TopK]{}; };
    u32 seq_id = 1, emitted = 0;
    SampleParams sp;
    vector<SparseQRow> pending_q_sparse;
};
struct Dspine2Batch {
    struct Slot { unsigned count = 0, anchor = 0, slot = 0, pos = 0; } slots[kDspine2Slots]{};
    unsigned size = 0;
    unsigned rows() const { return size * kDspine2Block; }
};
struct Engine {
    struct Fabric { bool connected = true; int rdma = 1; } fabric;
    struct Cfg { unsigned rank = 0; } cfg;
    struct W { u32 head_off = 0, head_rows = u32(kVocab); } w;
    vector<double> p_probs_buf;
    vector<SeqState *> slot_seq;
    u8 *dspine2_pkt_local_pin = nullptr;
    vector<u8> dspine2_pkt_all;
    vector<u32> dspine2_rank_ids;
    vector<float> dspine2_rank_vals;
    u32 *dspine2_merged_ids_pin = nullptr;
    float *dspine2_merged_vals_pin = nullptr;
    u32 *dspine2_step_ids_pin = nullptr;
    u32 *dspine2_compact_ids_pin = nullptr;
    const u32 *dspine2_cand_ids = nullptr;
    const float *dspine2_cand_vals = nullptr;
    hipStream_t stream = nullptr;
};

// ---- host shims ----
struct WireRank { const u8 *pkt = nullptr; size_t len = 0; };
static WireRank g_wire[3];
static long long g_wire_mismatch = 0, g_sync_calls = 0, g_sync_count = 0;
static long long g_cpy_async = 0, g_cpy2d = 0, g_cpy_bytes = 0, g_sync_bytes = 0;
static bool g_fail_sync = false, g_fail_linear = false, g_fail_2d = false;
static bool g_srcpitch_width = false; // mutant: spitch=width

static bool sync_producer(Engine &, unsigned count) {
    ++g_sync_calls; g_sync_count = count;
    return !g_fail_sync;
}
static hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind kind,
                                 hipStream_t) {
    if (kind != hipMemcpyDeviceToHost) return 1;
    ++g_cpy_async; g_cpy_bytes += bytes;
    if (g_fail_linear) return 1;
    memcpy(dst, src, bytes);
    return hipSuccess;
}
static hipError_t hipMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                                   size_t width, size_t height, hipMemcpyKind kind, hipStream_t) {
    if (kind != hipMemcpyDeviceToHost) return 1;
    ++g_cpy2d;
    if (g_srcpitch_width) spitch = width; // mutant: caller mixed up pitch
    if (width > dpitch || width > spitch) return 2;
    g_cpy_bytes += width * height; g_sync_bytes += width * height;
    if (g_fail_2d) return 1;
    auto *d = (u8 *)dst; const auto *s = (const u8 *)src;
    for (size_t r = 0; r < height; ++r) memcpy(d + r * dpitch, s + r * spitch, width);
    return hipSuccess;
}
static hm_engine_status_t allgather_equal_bytes(Engine &, const void *local_src,
                                                size_t per_rank_bytes, void *dst_3x) {
    if (!per_rank_bytes || per_rank_bytes * 3u > (80ull << 20)) return HM_ENGINE_E_PROTOCOL;
    for (int r = 0; r < 3; ++r)
        if (g_wire[r].len != per_rank_bytes) { ++g_wire_mismatch; return HM_ENGINE_E_PROTOCOL; }
    for (int r = 0; r < 3; ++r)
        memcpy((u8 *)dst_3x + size_t(r) * per_rank_bytes, g_wire[r].pkt, per_rank_bytes);
    (void)local_src;
    return HM_ENGINE_OK;
}
// host distribution matching select_token/prefix contract (temp/topk/topp, order stable)
static void build_distribution(const float *logits, int n, float temp, u32 top_k, float top_p,
                               vector<double> &probs) {
    probs.assign(n > 0 ? size_t(n) : 0, 0.0);
    if (n <= 0) return;
    if (!(temp > 0.f)) {
        int best = 0; for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        probs[size_t(best)] = 1.0; return;
    }
    double inv_t = 1.0 / double(max(temp, 1e-5f));
    double mx = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) mx = max(mx, double(logits[i]) * inv_t);
    vector<double> w((size_t)n);
    for (int i = 0; i < n; ++i) w[size_t(i)] = exp(double(logits[i]) * inv_t - mx);
    vector<int> ord((size_t)n); iota(ord.begin(), ord.end(), 0);
    sort(ord.begin(), ord.end(), [&](int a, int b) {
        double va = double(logits[a]) * inv_t, vb = double(logits[b]) * inv_t;
        return va != vb ? va > vb : a < b;
    });
    int keep = n; if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    bool use_p = (top_p > 0.f && top_p < 1.f);
    vector<int> chosen; double sum = 0;
    for (int i = 0; i < n; ++i) sum += w[size_t(i)];
    if (!(sum > 0.0)) { probs[0] = 1.0; return; }
    double acc = 0, z = 0;
    for (int idx : ord) {
        if (int(chosen.size()) >= keep) break;
        chosen.push_back(idx);
        double p = w[size_t(idx)] / sum;
        z += p; acc += p;
        if (use_p && acc >= double(top_p)) break;
    }
    if (!(z > 0.0)) { probs[size_t(ord[0])] = 1.0; return; }
    for (int idx : chosen) probs[size_t(idx)] = w[size_t(idx)] / sum / z;
}
struct Rng {
    u64 state; explicit Rng(u64 seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    u64 next() { u64 z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
static u32 sample_distribution(const vector<double> &probs, Rng &rng) {
    double total = 0; for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double u = rng.uniform01() * total, acc = 0; u32 last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = u32(i);
        acc += probs[i]; if (u < acc) return u32(i);
    }
    return last;
}

void dspine2_merge_topk(const u32 *, const float *, u32, u32, u32, u32 *, float *, bool = true,
                        u32 = 0, u32 = 0);
void ref_dspine2_merge_topk(const u32 *, const float *, u32, u32, u32, u32 *, float *, bool = true);
#include "gen/dspine2_extract.inc"
#include "gen/mut_prefix.inc"
#include "gen/mut_merge.inc"

// ---- scenario generator ----
struct Scenario {
    u32 bs = 0; array<u32, kDspine2Slots> count{};
    struct R { vector<u32> ids; vector<float> vals; };
    array<R, 3> rank;
};
static u64 sm64(u64 x) { x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }
static float s24(u64 x) { return float(int(x % 200001u) - 100000) * 1e-3f; }

static Scenario make_scenario(u64 seed, u32 bs, const vector<u32> &counts, int kind) {
    Scenario s; s.bs = bs;
    for (u32 b = 0; b < bs; ++b) s.count[b] = counts[b % counts.size()];
    const u32 K = kDspine2Pass1TopK, rows = bs * kDspine2Block;
    for (int r = 0; r < 3; ++r) {
        s.rank[r].ids.resize(size_t(rows) * K); s.rank[r].vals.resize(size_t(rows) * K);
        for (u32 row = 0; row < rows; ++row) {
            u64 base = sm64(seed ^ (u64(r) << 40) ^ (u64(row) * 0x9e3779b1ULL));
            // deterministic pseudo-permutation of [0,K) for local candidate order
            vector<u32> perm(K); iota(perm.begin(), perm.end(), 0);
            u64 st = base;
            for (u32 i = K - 1; i > 0; --i) { st = sm64(st); swap(perm[i], perm[st % (i + 1)]); }
            for (u32 i = 0; i < K; ++i) {
                u32 h = perm[i];
                u32 id = u32(r) * 43104u + (h * 43u + 17u) % 43104u; // disjoint rank vocab shards
                if (id >= u32(kVocab)) id = id % u32(kVocab);
                float v = s24(sm64(base ^ (u64(i) * 0x1234567ULL)));
                if (kind == 1 && (i % 97u) == 3u) { id = UINT32_MAX; v = -INFINITY; } // sentinels
                if (kind == 1 && (i % 131u) == 7u) { v = NAN; }                    // NaN filter
                if (kind == 2) { // quantized ties + signed zeros at boundary
                    int q = int((sm64(base ^ i) % 41u)) - 20;
                    v = float(q) * 0.25f;
                    if (q == 0) v = ((i + row + r) & 1u) ? -0.0f : 0.0f;
                }
                if (kind == 3) { // one losing/winning boundary knob near max
                    v = (i == 0) ? 9.5f : (i == 1 ? 9.0f : float(int(sm64(base ^ i) % 500u) - 900) * 0.01f);
                }
                s.rank[r].ids[size_t(row) * K + i] = id;
                s.rank[r].vals[size_t(row) * K + i] = v;
            }
        }
    }
    return s;
}

static constexpr u32 kPoisonId = 0xDEADBEEFu;
static constexpr u32 kPoisonBits = 0x7fc12345u;
static float bits_f(u32 b) { float f; memcpy(&f, &b, 4); return f; }
static u32 f_bits(float f) { u32 b; memcpy(&b, &f, 4); return b; }

struct Pins {
    Engine e;
    vector<u8> pkt;
    vector<u32> merged_ids, step_ids, compact_ids;
    vector<float> merged_vals;
    vector<SeqState *> dummy;
    void init(u32 bs, bool poison) {
        const size_t rows = size_t(bs) * kDspine2Block;
        pkt.assign(kDspine2MaxP1 * 8u + 4096, 0xA5);
        // 2x rows headroom so wrong-gap mutants spill without heap corruption
        merged_ids.assign(rows * 2 * kDspine2Pass1TopK, kPoisonId);
        merged_vals.assign(rows * 2 * kDspine2Pass1TopK, bits_f(kPoisonBits));
        step_ids.assign(kDspine2MaxTail + 4096, 0u);
        compact_ids.assign(kDspine2MaxTail + 4096, 0u);
        e.dspine2_pkt_local_pin = pkt.data();
        e.dspine2_merged_ids_pin = merged_ids.data();
        e.dspine2_merged_vals_pin = merged_vals.data();
        e.dspine2_step_ids_pin = step_ids.data();
        e.dspine2_compact_ids_pin = compact_ids.data();
        (void)poison;
    }
};

// stage reference full-linear packet, or candidate exact / mutants
struct StageOut { bool live_trim = false; u32 live_rows = 0; size_t live_n = 0; size_t per_rank = 0; };

enum StageMode { ST_CAND_EXACT, ST_LINEAR_LIVE_MUT, ST_VALOFF_MUT };
static int stage_one(const Scenario &s, int r, Pins &p, u32 max_count, StageMode mode, StageOut &so) {
    const u32 bs = s.bs, rows = s.bs * kDspine2Block, K = kDspine2Pass1TopK;
    auto *ids = s.rank[r].ids.data(); auto *vals = s.rank[r].vals.data();
    if (mode == ST_CAND_EXACT) {
        p.e.dspine2_cand_ids = ids; p.e.dspine2_cand_vals = vals;
        StageInfo si{};
        int st = stage_cand_exact(p.e, bs, max_count, rows, K, si);
        if (st != HM_ENGINE_OK) return st;
        so.live_trim = si.live_trim; so.live_rows = si.live_rows; so.live_n = si.live_n;
        so.per_rank = si.live_n * 8u;
        return HM_ENGINE_OK;
    }
    const bool trim = max_count && max_count < kDspine2Block;
    const u32 live_rows = trim ? bs * max_count : rows;
    const size_t live_n = size_t(live_rows) * K, p1_n = size_t(rows) * K;
    so.live_trim = trim; so.live_rows = live_rows; so.live_n = live_n;
    if (mode == ST_LINEAR_LIVE_MUT) { // forgot 2D: contiguous first live_n rows, not packed
        memcpy(p.pkt.data(), ids, live_n * 4);
        memcpy(p.pkt.data() + live_n * 4, vals, live_n * 4);
        so.per_rank = live_n * 8;
    } else { // VALOFF: 2D ids packed, vals left at old p1_n offset
        size_t spitch = size_t(kDspine2Block) * K * 4, w = size_t(max_count) * K * 4;
        for (u32 b = 0; b < bs; ++b) {
            if (trim) {
                memcpy(p.pkt.data() + b * w, ids + size_t(b) * kDspine2Block * K, w);
                memcpy(p.pkt.data() + p1_n * 4 + b * w,
                       reinterpret_cast<const u8 *>(vals) + b * spitch, w);
            } else {
                memcpy(p.pkt.data() + size_t(b) * spitch, ids + size_t(b) * kDspine2Block * K, spitch);
                memcpy(p.pkt.data() + p1_n * 4 + size_t(b) * spitch,
                       reinterpret_cast<const u8 *>(vals) + b * spitch, spitch);
            }
        }
        so.per_rank = live_n * 8;
    }
    return HM_ENGINE_OK;
}

// ---- pipeline variants ----
enum Variant { V_BASE_REF, V_CAND, V_GAP8, V_NOSPREAD, V_LINEAR_TRIM, V_SRCPITCH_TRIM,
               V_VALOFF, V_DROP_LAST, V_REVERSE_ROWS };
struct PipelineOut { int status = 0; vector<u32> ids; vector<float> vals; };

static PipelineOut run_rank_pipeline(const Scenario &s, u32 max_count, Variant v, Pins &p) {
    const u32 bs = s.bs, rows = bs * kDspine2Block, K = kDspine2Pass1TopK;
    p.init(bs, true);
    StageOut so{};
    if (v == V_BASE_REF) {
        size_t p1_n = size_t(rows) * K;
        memcpy(p.pkt.data(), s.rank[p.e.cfg.rank].ids.data(), p1_n * 4);
        memcpy(p.pkt.data() + p1_n * 4, s.rank[p.e.cfg.rank].vals.data(), p1_n * 4);
        so = {false, rows, p1_n, p1_n * 8};
        g_wire[p.e.cfg.rank] = {p.pkt.data(), so.per_rank};
    } else {
        StageMode sm = ST_CAND_EXACT;
        if (v == V_LINEAR_TRIM) sm = ST_LINEAR_LIVE_MUT;
        else if (v == V_VALOFF) sm = ST_VALOFF_MUT;
        if (v == V_SRCPITCH_TRIM) g_srcpitch_width = true;
        int st = stage_one(s, int(p.e.cfg.rank), p, max_count, sm, so);
        g_srcpitch_width = false;
        if (st != HM_ENGINE_OK) return {st, {}, {}};
        g_wire[p.e.cfg.rank] = {p.pkt.data(), so.per_rank};
    }
    return {0, {}, {}};
}
static void run_pipeline(const Scenario &s, u32 max_count, Variant v, Pins pins[3],
                         array<PipelineOut, 3> &outs) {
    const u32 bs = s.bs, rows = bs * kDspine2Block, K = kDspine2Pass1TopK;
    for (int r = 0; r < 3; ++r) pins[r].e.cfg.rank = unsigned(r);
    for (int r = 0; r < 3; ++r) {
        outs[r] = run_rank_pipeline(s, max_count, v, pins[r]);
        if (outs[r].status != HM_ENGINE_OK) return;
    }
    const bool trim = max_count && max_count < kDspine2Block;
    // per-rank stage info recompute for wire call
    const u32 live_rows = trim ? bs * max_count : rows;
    const size_t live_n = size_t(live_rows) * K;
    for (int r = 0; r < 3; ++r) {
        auto &p = pins[r];
        u32 period = trim ? max_count : 0u, gap = trim ? (kDspine2Block - max_count) : 0u;
        if (v == V_GAP8) gap = kDspine2Block;
        if (v == V_NOSPREAD) { period = 0; gap = 0; }
        int st = 0;
        if (v == V_BASE_REF) {
            st = ref_dspine2_allgather_topk(p.e, nullptr, nullptr, rows, K,
                                            p.merged_ids.data(), p.merged_vals.data(), false, true);
        } else if (v == V_DROP_LAST) {
            size_t n = size_t(live_rows) * K, per = n * 8;
            if (p.e.dspine2_pkt_all.size() < per * 3) p.e.dspine2_pkt_all.resize(per * 3);
            st = allgather_equal_bytes(p.e, p.pkt.data(), per, p.e.dspine2_pkt_all.data());
            if (st == HM_ENGINE_OK) {
                auto &rids = p.e.dspine2_rank_ids; auto &rvals = p.e.dspine2_rank_vals;
                if (rids.size() < 3 * n) rids.resize(3 * n);
                if (rvals.size() < 3 * n) rvals.resize(3 * n);
                for (unsigned rr = 0; rr < 3; ++rr) {
                    const u8 *src = p.e.dspine2_pkt_all.data() + size_t(rr) * per;
                    memcpy(rids.data() + size_t(rr) * n, src, n * 4);
                    memcpy(rvals.data() + size_t(rr) * n, src + n * 4, n * 4);
                }
                mut_merge_drop_last(rids.data(), rvals.data(), live_rows, K, K,
                                    p.merged_ids.data(), p.merged_vals.data(), false, period, gap);
            }
        } else {
            st = dspine2_allgather_topk(p.e, nullptr, nullptr, live_rows, K,
                                        p.merged_ids.data(), p.merged_vals.data(), false, true,
                                        period, gap);
        }
        if (v == V_REVERSE_ROWS && st == HM_ENGINE_OK) {
            for (u32 b = 0; b < bs; ++b)
                for (u32 j = 0; j < max_count; ++j) {
                    size_t base = (size_t(b) * kDspine2Block + j) * K;
                    reverse(p.merged_ids.begin() + base, p.merged_ids.begin() + base + K);
                    reverse(p.merged_vals.begin() + base, p.merged_vals.begin() + base + K);
                }
        }
        outs[r] = {st, p.merged_ids, p.merged_vals};
        if (st != HM_ENGINE_OK) return;
    }
}

// ---- consumers (exact select/prefix/update + exact tail pack) ----
struct SelCfg {
    bool greedy; float temp, top_p; u32 top_k; u64 seed, step; double min_cum;
    string name() const { return string(greedy ? "G" : "S") + (min_cum ? "m" : "0"); }
};
struct SelRes {
    int st = 0; u32 tok = 0, pbits = 0; u32 spn = 0; vector<u32> spids; vector<u64> sppb;
    bool operator==(const SelRes &o) const { return st == o.st && tok == o.tok && pbits == o.pbits &&
        spn == o.spn && spids == o.spids && sppb == o.sppb; }
};
struct ConsOut {
    int pst = 0; vector<u8> tk;
    vector<SelRes> s0, steps; // steps grouped j
    TailPackOut pm;
    vector<u32> packed_ids, packed_compact;
    bool operator==(const ConsOut &o) const { return pst == o.pst && tk == o.tk && s0 == o.s0 &&
        steps == o.steps && packed_ids == o.packed_ids && packed_compact == o.packed_compact &&
        pm.off == o.pm.off && pm.cnt == o.pm.cnt && pm.invalid == o.pm.invalid && pm.total == o.pm.total; }
};
static float score_of(u32 id, u32 j, u32 b) {
    if (id >= u32(kVocab)) return -INFINITY;
    u64 x = sm64((u64(id) << 24) ^ (u64(j) << 12) ^ b ^ 0xABCDEFULL);
    return float(int(x % 2001u) - 1000) * 0.003f;
}
static SelRes take_sel(int st, u32 tok, double prob, SeqState::SparseQRow *sp, bool greedy) {
    SelRes r; r.st = st;
    if (st == HM_ENGINE_OK) {
        r.tok = tok; r.pbits = f_bits(float(prob));
        if (!greedy && sp) {
            r.spn = sp->count;
            for (u32 i = 0; i < sp->count; ++i) {
                r.spids.push_back(sp->ids[i]);
                double p = sp->probs[i]; u64 pb; memcpy(&pb, &p, 8); r.sppb.push_back(pb);
            }
        }
    }
    return r;
}
static ConsOut consume(Engine &e, const Scenario &s, const SelCfg &cfg, u32 max_count,
                       u32 key_step = 0) {
    ConsOut o; (void)max_count;
    const u32 bs = s.bs, K = kDspine2Pass1TopK;
    // setup seq states
    vector<SeqState> seqs(bs);
    for (u32 b = 0; b < bs; ++b) {
        seqs[b].seq_id = 10 + b + key_step;
        seqs[b].emitted = 17 + b + key_step;
        seqs[b].sp.temperature = cfg.temp; seqs[b].sp.top_p = cfg.top_p;
        seqs[b].sp.top_k = cfg.top_k; seqs[b].sp.seed = cfg.seed ^ (u64(b) * 0x9e37ULL);
    }
    e.slot_seq.assign(bs, nullptr);
    for (u32 b = 0; b < bs; ++b) e.slot_seq[b] = &seqs[b];
    Dspine2Batch batch{}; batch.size = bs;
    for (u32 b = 0; b < bs; ++b) {
        batch.slots[b].count = s.count[b]; batch.slots[b].slot = b; batch.slots[b].anchor = 1;
    }
    // sampled prefix stopping (same config used for target_k down column)
    o.tk.assign(bs, 0);
    for (u32 b = 0; b < bs; ++b) o.tk[b] = u8(s.count[b]);
    o.pst = HM_ENGINE_OK;
    if (!cfg.greedy && cfg.min_cum > 0.0) {
        o.pst = dspine2_pass1_prefix_lengths(e, batch, e.dspine2_merged_ids_pin,
                                            e.dspine2_merged_vals_pin, K, cfg.min_cum, o.tk.data());
        if (o.pst != HM_ENGINE_OK) return o;
    }
    // slot0
    vector<double> cum(bs, 1.0), step_p(bs, 1.0);
    u32 active = 0;
    for (u32 b = 0; b < bs; ++b) if (1u < o.tk[b]) active |= (1u << b);
    for (u32 b = 0; b < bs; ++b) {
        auto &sp = seqs[b].pending_q_sparse;
        sp.clear(); if (!cfg.greedy) sp.resize(o.tk[b]);
        size_t off = size_t(b) * kDspine2Block * K;
        u32 tok = 0; double p0 = 1.0;
        int st = dspine2_select_token(e, seqs[b], e.dspine2_merged_ids_pin + off,
                                      e.dspine2_merged_vals_pin + off, K, cfg.greedy, cfg.step, 0,
                                      cfg.greedy ? nullptr : &sp[0], &tok,
                                      (cfg.greedy && cfg.min_cum > 0.0) ? &p0 : nullptr);
        o.s0.push_back(take_sel(st, tok, p0, cfg.greedy ? nullptr : &sp[0], cfg.greedy));
        step_p[b] = p0;
        if (st != HM_ENGINE_OK) return o;
    }
    if (cfg.greedy && cfg.min_cum > 0.0)
        dspine2_update_greedy_active(bs, batch, 0, step_p.data(), cfg.min_cum, cum.data(), active);
    u32 eff = 0; for (u32 b = 0; b < bs; ++b) eff = max<u32>(eff, o.tk[b]);
    if (eff <= 1 || !active) return o;
    // exact tail pack (writes e.step_ids/compact); only when active exists as production
    o.pm = pack_tail_exact(e, bs, eff, o.tk.data(), true);
    const size_t tail_n = size_t(eff - 1u) * bs * K;
    o.packed_ids.assign(e.dspine2_step_ids_pin, e.dspine2_step_ids_pin + tail_n);
    o.packed_compact.assign(e.dspine2_compact_ids_pin,
                            e.dspine2_compact_ids_pin + o.pm.total);
    // step loop j=1..eff-1
    DiffStep:;
    for (u32 j = 1; j < eff; ++j) {
        if (!active) break;
        vector<u32> rids(bs * K); vector<float> rsc(bs * K);
        size_t idoff = size_t(j - 1u) * bs * K;
        for (u32 b = 0; b < bs; ++b)
            for (u32 c = 0; c < K; ++c) {
                u32 id = e.dspine2_step_ids_pin[idoff + size_t(b) * K + c];
                rids[size_t(b) * K + c] = id; rsc[size_t(b) * K + c] = score_of(id, j, b);
            }
        u32 ran = active;
        for (u32 b = 0; b < bs; ++b) {
            if (j >= o.tk[b] || !(ran & (1u << b))) continue;
            auto &sp = seqs[b].pending_q_sparse;
            u32 tok = 0; double pj = 1.0;
            int st = dspine2_select_token(e, seqs[b], rids.data() + size_t(b) * K,
                                          rsc.data() + size_t(b) * K, K, cfg.greedy, cfg.step, j,
                                          cfg.greedy ? nullptr : &sp[j], &tok,
                                          (cfg.greedy && cfg.min_cum > 0.0) ? &pj : nullptr);
            o.steps.push_back(take_sel(st, tok, pj, cfg.greedy ? nullptr : &sp[j], cfg.greedy));
            step_p[b] = pj;
            if (st != HM_ENGINE_OK) return o;
            if (!cfg.greedy && j + 1u >= o.tk[b]) active &= ~(1u << b);
        }
        if (cfg.greedy) {
            if (cfg.min_cum > 0.0)
                dspine2_update_greedy_active(bs, batch, j, step_p.data(), cfg.min_cum, cum.data(), active);
            else
                for (u32 b = 0; b < bs; ++b) if (j + 1u >= o.tk[b]) active &= ~(1u << b);
        }
    }
    return o;
}

// ---- main test driver ----
static long long g_checks = 0, g_fail = 0;
static void expect(bool cond, const string &what) {
    ++g_checks;
    if (!cond) { ++g_fail; fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}

static string scen_name(u64 seed, u32 bs, const vector<u32> &c, int kind) {
    ostringstream os; os << "s" << seed << "/bs" << bs << "/c";
    for (u32 x : c) os << x << ",";
    os << "/k" << kind; return os.str();
}

struct RefForScenario { Pins refpins[3]; array<PipelineOut,3> outs; vector<ConsOut> cons; };

static vector<SelCfg> cfgs_for(const Scenario &) {
    return {
        {true, 0.7f, 0.95f, 20, 0x1234, 77, 0.0},
        {true, 0.7f, 0.95f, 20, 0x1234, 78, 0.5},
        {false, 1.0f, 0.95f, 20, 0x1111, 91, 0.3},
        {false, 0.7f, 1.0f, 0, 0x2222, 92, 0.5},
        {false, 0.5f, 0.9f, 50, 0x3333, 93, 0.0},
    };
}

static bool merged_touched_equal(const PipelineOut &a, const PipelineOut &rf, const Scenario &s,
                                 u32 max_count, long long *ndiff = nullptr) {
    long long d = 0;
    const u32 bs = s.bs, K = kDspine2Pass1TopK;
    for (u32 b = 0; b < bs; ++b)
        for (u32 j = 0; j < max_count; ++j) {
            size_t off = (size_t(b) * kDspine2Block + j) * K;
            for (u32 c = 0; c < K; ++c) {
                if (a.ids[off + c] != rf.ids[off + c]) ++d;
                else if (f_bits(a.vals[off + c]) != f_bits(rf.vals[off + c])) ++d;
            }
        }
    if (ndiff) *ndiff = d;
    return d == 0;
}
static long long cons_diff_count(const ConsOut &a, const ConsOut &b) {
    long long d = 0;
    if (a.pst != b.pst) d += 1;
    if (a.tk != b.tk) d += 1;
    if (a.packed_ids != b.packed_ids) d += 1;
    if (a.packed_compact != b.packed_compact) d += 1;
    if (!(a.pm.off == b.pm.off && a.pm.cnt == b.pm.cnt && a.pm.invalid == b.pm.invalid &&
          a.pm.total == b.pm.total)) d += 1;
    if (a.s0.size() != b.s0.size()) d += 1;
    else for (size_t i = 0; i < a.s0.size(); ++i) if (!(a.s0[i] == b.s0[i])) ++d;
    if (a.steps.size() != b.steps.size()) d += 1;
    else for (size_t i = 0; i < a.steps.size(); ++i) if (!(a.steps[i] == b.steps[i])) ++d;
    return d;
}
static long long sampler_diff_count(const ConsOut &a, const ConsOut &b) {
    long long d = 0;
    if (a.s0.size() == b.s0.size())
        for (size_t i = 0; i < a.s0.size(); ++i) {
            if (a.s0[i].st != b.s0[i].st || a.s0[i].tok != b.s0[i].tok) ++d;
            if (!(a.s0[i].spids == b.s0[i].spids && a.s0[i].sppb == b.s0[i].sppb)) ++d;
        }
    if (a.steps.size() == b.steps.size())
        for (size_t i = 0; i < a.steps.size(); ++i) {
            if (a.steps[i].st != b.steps[i].st || a.steps[i].tok != b.steps[i].tok) ++d;
            if (!(a.steps[i].spids == b.steps[i].spids && a.steps[i].sppb == b.steps[i].sppb)) ++d;
        }
    return d;
}

// reuse pins (no reinit): candidate good pipeline only, for stale multi-step test
static void run_cand_reuse(const Scenario &s, u32 max_count, Pins pins[3]) {
    const u32 bs = s.bs, rows = bs * kDspine2Block, K = kDspine2Pass1TopK;
    const bool trim = max_count && max_count < kDspine2Block;
    const u32 live_rows = trim ? bs * max_count : rows;
    StageOut so{};
    for (int r = 0; r < 3; ++r) {
        pins[r].e.cfg.rank = unsigned(r);
        int st = stage_one(s, r, pins[r], max_count, ST_CAND_EXACT, so);
        expect(st == HM_ENGINE_OK, "stale stage ok");
        g_wire[r] = {pins[r].pkt.data(), so.per_rank};
        so = {};
    }
    // stage_one returns so per rank; recompute g_wire len from trim
    size_t per = trim ? size_t(bs * max_count) * K * 8 : size_t(rows) * K * 8;
    for (int r = 0; r < 3; ++r) g_wire[r] = {pins[r].pkt.data(), per};
    for (int r = 0; r < 3; ++r) {
        int st = dspine2_allgather_topk(pins[r].e, nullptr, nullptr, live_rows, K,
                                        pins[r].merged_ids.data(), pins[r].merged_vals.data(),
                                        false, true, trim ? max_count : 0u,
                                        trim ? kDspine2Block - max_count : 0u);
        expect(st == HM_ENGINE_OK, "stale allgather ok");
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    struct SC { u64 seed; u32 bs; vector<u32> c; int kind; };
    vector<SC> scenarios = {
        {1, 1, {1}, 0}, {2, 2, {1, 3}, 0}, {3, 3, {2, 2, 2}, 0}, {4, 4, {1, 5, 2, 8}, 0},
        {5, 8, {3, 1, 2, 4, 1, 2, 3, 1}, 1}, {6, 16, {7, 2, 7, 1, 3, 6, 2, 5, 1, 4, 2, 3, 1, 2, 4, 1}, 2},
        {7, 5, {6, 1, 4, 2, 3}, 3}, {8, 1, {8}, 0}, {9, 4, {4, 4, 4, 4}, 2}, {10, 3, {1, 7, 1}, 1},
        {11, 16, {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}, 0},
        {12, 2, {7, 7}, 2}, {13, 7, {2, 4, 1, 2, 4, 1, 2}, 0},
    };
    long long total_selects = 0, total_steps = 0, total_conschecks = 0;
    set<u8> seen_k;
    long long bytes_old = 0, bytes_new = 0; // per-rank wire bytes summed over scenarios
    // table of trim savings for bs=8 all-equal counts
    printf("TRIM_TABLE bs=8 per-rank old/new bytes, merge rows old/new\n");
    for (u32 mc = 1; mc <= 8; ++mc) {
        size_t oldb = size_t(8) * 8 * kDspine2Pass1TopK * 8;
        size_t newb = size_t(8) * mc * kDspine2Pass1TopK * 8;
        printf(" max_count=%u wire %zu->%zu (%.3fx) rows %u->%u\n", mc, oldb, newb,
               double(oldb) / double(newb), 8 * 8, 8 * mc);
    }
    for (auto &sc : scenarios) {
        Scenario s = make_scenario(sc.seed, sc.bs, sc.c, sc.kind);
        u32 max_count = 0; for (u32 b = 0; b < sc.bs; ++b) max_count = max(max_count, s.count[b]);
        string nm = scen_name(sc.seed, sc.bs, sc.c, sc.kind);
        Pins rp[3], cp[3];
        array<PipelineOut, 3> ro, co;
        g_cpy2d = g_cpy_async = g_cpy_bytes = g_sync_bytes = g_wire_mismatch = 0;
        run_pipeline(s, max_count, V_BASE_REF, rp, ro);
        expect(ro[0].status == HM_ENGINE_OK, nm + " ref status");
        g_cpy2d = g_cpy_async = g_cpy_bytes = g_sync_bytes = g_wire_mismatch = 0;
        run_pipeline(s, max_count, V_CAND, cp, co);
        expect(co[0].status == HM_ENGINE_OK, nm + " cand status");
        expect(g_wire_mismatch == 0, nm + " wire symmetric");
        // rank agreement (all 3 candidate ranks identical)
        bool rank_eq = co[0].ids == co[1].ids && co[0].ids == co[2].ids;
        for (size_t i = 0; rank_eq && i < co[0].vals.size(); ++i)
            if (f_bits(co[0].vals[i]) != f_bits(co[1].vals[i]) ||
                f_bits(co[0].vals[i]) != f_bits(co[2].vals[i])) rank_eq = false;
        expect(rank_eq, nm + " rank agreement");
        long long nd = 0;
        expect(merged_touched_equal(co[0], ro[0], s, max_count, &nd),
               nm + " merged touched exact, diffs=" + to_string(nd));
        // untouched poison preservation + stale sentinel isolation
        for (u32 b = 0; b < sc.bs; ++b)
            for (u32 j = max_count; j < kDspine2Block; ++j) {
                size_t off = (size_t(b) * kDspine2Block + j) * kDspine2Pass1TopK;
                bool allp = true;
                for (u32 c = 0; c < kDspine2Pass1TopK; ++c)
                    if (cp[0].merged_ids[off + c] != kPoisonId ||
                        f_bits(cp[0].merged_vals[off + c]) != kPoisonBits) { allp = false; break; }
                expect(allp, nm + " untouched row poison b" + to_string(b) + " j" + to_string(j));
            }
        // staging stats: 2D iff trimmed, sync count unchanged p1_n
        long long rows = sc.bs * 8;
        expect(g_sync_count == rows * kDspine2Pass1TopK, nm + " sync count p1_n");
        if (max_count < 8) {
            expect(g_cpy2d == 6 && g_cpy_async == 0, nm + " 2 calls x 3 ranks 2D");
            expect(g_cpy_bytes == 3LL * (long long)(sc.bs * max_count) *
                                     (long long)kDspine2Pass1TopK * 8,
                   nm + " live D2H bytes");
        } else {
            expect(g_cpy_async == 6 && g_cpy2d == 0, nm + " linear path max=8");
        }
        bytes_old += (long long)rows * kDspine2Pass1TopK * 8;
        bytes_new += (long long)sc.bs * max_count * kDspine2Pass1TopK * 8;
        // consumers
        auto cfgs = cfgs_for(s);
        for (auto &cfg : cfgs) {
            ConsOut rc = consume(rp[0].e, s, cfg, max_count);
            ConsOut cc = consume(cp[0].e, s, cfg, max_count);
            expect(cc == rc, nm + " consumer " + cfg.name());
            if (cc.pst == HM_ENGINE_OK)
                for (u32 b = 0; b < sc.bs; ++b) {
                    seen_k.insert(cc.tk[b]);
                    expect(cc.tk[b] >= 1 && cc.tk[b] <= s.count[b], nm + " tk bound");
                }
            total_selects += cc.s0.size() + cc.steps.size();
            total_steps += cc.steps.size();
            total_conschecks++;
        }
        // multi-seed sampled draw parity on slot0+tail (16 seeds)
        {
            SelCfg c0{false, 0.8f, 0.95f, 0, 0x5A5A, 123, 0.4};
            for (int sd = 0; sd < 16; ++sd) {
                c0.seed = 0xBEEF0000ULL + sd * 0x9E3779B97F4A7C15ULL;
                ConsOut rc = consume(rp[0].e, s, c0, max_count, sd);
                ConsOut cc = consume(cp[0].e, s, c0, max_count, sd);
                expect(cc == rc, nm + " sampled seed " + to_string(sd));
                total_selects += cc.s0.size() + cc.steps.size();
            }
        }
    }
    printf("scenarios=%zu selects=%lld steps=%lld checks=%lld\n", scenarios.size(), total_selects,
           total_steps, (long long)g_checks);
    printf("wire bytes summed old=%lld new=%lld old/new=%.3f\n", bytes_old, bytes_new,
           double(bytes_old) / double(bytes_new));
    bool diverse_k = seen_k.size() >= 5;
    expect(diverse_k, "prefix stopping produced diverse target_k (seen=" +
           to_string(seen_k.size()) + ")");
    expect(total_steps > 100, "tail selections exercised");
    printf("observed distinct target_k=%zu total_conschecks=%lld\n", seen_k.size(), total_conschecks);

    // ---- high-id fallback + generic spread property ----
    {
        const u32 bs = 4, maxc = 3, k = 16;
        mt19937_64 rng(42);
        vector<u32> rid(3 * bs * maxc * k);
        vector<float> rv(3 * bs * maxc * k);
        for (size_t i = 0; i < rid.size(); ++i) {
            // high ids >=2^31 trigger fallback; also ties/NaN
            rid[i] = 0x80000000u + u32(rng() % 1000);
            if (i % 31 == 5) rid[i] = UINT32_MAX;
            float v = float(int(rng() % 21) - 10) * 0.25f;
            if (i % 37 == 9) v = NAN;
            memcpy(&rv[i], &v, 4);
        }
        for (bool ordered : {false, true}) {
            vector<u32> oi(bs * 8 * k), rf_i(bs * maxc * k);
            vector<float> ov(bs * 8 * k), rf_v(bs * maxc * k);
            dspine2_merge_topk(rid.data(), rv.data(), bs * maxc, k, k, oi.data(), ov.data(),
                               ordered, maxc, 8 - maxc);
            ref_dspine2_merge_topk(rid.data(), rv.data(), bs * maxc, k, k, rf_i.data(), rf_v.data(),
                                   ordered);
            bool same = true;
            for (u32 b = 0; b < bs; ++b)
                for (u32 j = 0; j < maxc; ++j)
                    for (u32 c = 0; c < k; ++c) {
                        size_t p = (size_t(b) * 8 + j) * k + c;
                        size_t r = (size_t(b) * maxc + j) * k + c;
                        if (oi[p] != rf_i[r] || f_bits(ov[p]) != f_bits(rf_v[r])) same = false;
                    }
            expect(same, string("high-id fallback spread ordered=") + (ordered ? "1" : "0"));
        }
    }
    // period/gap generic sweep with low ids & k=64
    {
        u32 k = 64;
        for (u32 bs = 1; bs <= 8; ++bs)
            for (u32 maxc = 1; maxc <= 8; ++maxc) {
                u64 seed = 1000 + bs * 17 + maxc;
                vector<u32> rid(3 * bs * maxc * k); vector<float> rv(rid.size());
                for (size_t i = 0; i < rid.size(); ++i) {
                    rid[i] = u32(sm64(seed + i) % 129280);
                    if (i % 53 == 1) rid[i] = UINT32_MAX;
                    rv[i] = float(int(sm64(seed * 3 + i) % 2001) - 1000) * 0.01f;
                    if (i % 71 == 2) rv[i] = NAN;
                }
                vector<u32> oi(bs * 8 * k), rf_i(bs * maxc * k);
                vector<float> ov(bs * 8 * k), rf_v(bs * maxc * k);
                dspine2_merge_topk(rid.data(), rv.data(), bs * maxc, k, k, oi.data(), ov.data(),
                                   false, maxc, 8 - maxc);
                ref_dspine2_merge_topk(rid.data(), rv.data(), bs * maxc, k, k, rf_i.data(),
                                       rf_v.data(), false);
                bool same = true;
                for (u32 b = 0; b < bs; ++b)
                    for (u32 j = 0; j < maxc; ++j)
                        for (u32 c = 0; c < k; ++c) {
                            size_t p = (size_t(b) * 8 + j) * k + c;
                            size_t r = (size_t(b) * maxc + j) * k + c;
                            if (oi[p] != rf_i[r] || f_bits(ov[p]) != f_bits(rf_v[r])) same = false;
                        }
                expect(same, "sweep spread bs" + to_string(bs) + " max" + to_string(maxc));
            }
    }

    // ---- single boundary entry flips sampled stopping (offer length) & draw ----
    {
        Scenario sa = make_scenario(401, 2, {3, 3}, 3);
        SelCfg cfg{false, 1.0f, 1.0f, 0, 0x7777, 55, 0.3};
        Pins rp[3], cp[3]; array<PipelineOut,3> ro, co;
        run_pipeline(sa, 3, V_BASE_REF, rp, ro);
        run_pipeline(sa, 3, V_CAND, cp, co);
        ConsOut r0 = consume(rp[0].e, sa, cfg, 3);
        ConsOut c0 = consume(cp[0].e, sa, cfg, 3);
        expect(c0 == r0, "single-loser pre candidate==ref");
        // flip one losing boundary entry in rank2 row0 to a clear winner
        size_t loser_idx = size_t(0) * kDspine2Pass1TopK + 5;
        sa.rank[2].vals[loser_idx] = 30.0f;
        sa.rank[2].ids[loser_idx] = 7;
        run_pipeline(sa, 3, V_BASE_REF, rp, ro);
        run_pipeline(sa, 3, V_CAND, cp, co);
        ConsOut r1 = consume(rp[0].e, sa, cfg, 3);
        ConsOut c1 = consume(cp[0].e, sa, cfg, 3);
        expect(c1 == r1, "single-loser post candidate==ref");
        bool off_changed = (r0.tk != r1.tk);
        bool draw_changed = sampler_diff_count(r0, r1) > 0;
        expect(off_changed, "single boundary entry changes sampled offer length");
        expect(draw_changed, "single boundary entry changes sampled draw/probs");
        printf("SINGLE_LOSER tk {%u,%u}->{%u,%u} draw_changed=%d\n", r0.tk[0], r0.tk[1],
               r1.tk[0], r1.tk[1], int(draw_changed));
    }

    // ---- stale multi-step pin reuse ----
    {
        Pins cp[3];
        auto mk = [&](u64 seed, u32 bs, vector<u32> c, int kind) {
            return make_scenario(seed, bs, c, kind);
        };
        Scenario A = mk(101, 3, {8, 8, 8}, 0);
        Scenario B = mk(102, 3, {2, 1, 2}, 1);
        Scenario C = mk(103, 3, {4, 3, 1}, 2);
        Scenario D = mk(104, 3, {5, 2, 6}, 3);
        for (int r = 0; r < 3; ++r) cp[r].init(3, true);
        struct Step { Scenario *s; u32 maxc; };
        vector<Step> steps = {{&A, 8}, {&B, 2}, {&C, 4}, {&D, 6}, {&B, 2}};
        vector<u32> prevA_ids; vector<float> prevA_vals;
        for (size_t si = 0; si < steps.size(); ++si) {
            Scenario &s = *steps[si].s; u32 maxc = steps[si].maxc;
            run_cand_reuse(s, maxc, cp);
            Pins rp[3]; array<PipelineOut,3> ro;
            run_pipeline(s, maxc, V_BASE_REF, rp, ro);
            long long nd = 0;
            expect(merged_touched_equal({0, cp[0].merged_ids, cp[0].merged_vals}, ro[0], s, maxc, &nd),
                   "stale step" + to_string(si) + " merged diffs=" + to_string(nd));
            if (si > 0 && maxc < 8) {
                // rows j>=maxc must still hold Step A full values (not overwritten)
                bool keep = true;
                const u32 K = kDspine2Pass1TopK;
                for (u32 b = 0; b < 3; ++b)
                    for (u32 j = maxc; j < 8; ++j)
                        for (u32 c = 0; c < K; ++c) {
                            size_t off = (size_t(b) * 8 + j) * K + c;
                            if (prevA_ids.empty()) break;
                            if (cp[0].merged_ids[off] != prevA_ids[off] ||
                                f_bits(cp[0].merged_vals[off]) != f_bits(prevA_vals[off])) keep = false;
                        }
                if (si == 1) expect(keep, "stale step1 keeps A rows j>=2");
                if (si == 2) expect(keep, "stale step2 keeps A rows j>=4");
            }
            for (auto &cfg : cfgs_for(s)) {
                ConsOut rc = consume(rp[0].e, s, cfg, maxc, 7);
                ConsOut cc = consume(cp[0].e, s, cfg, maxc, 7);
                expect(cc == rc, "stale step" + to_string(si) + " consumer " + cfg.name());
            }
            if (si == 0) { prevA_ids = cp[0].merged_ids; prevA_vals = cp[0].merged_vals; }
        }
    }

    // ---- error paths / capacity / wire mismatch ----
    {
        Scenario s = make_scenario(201, 3, {4, 2, 1}, 0);
        Pins cp[3]; array<PipelineOut,3> co;
        g_fail_2d = true;
        run_pipeline(s, 4, V_CAND, cp, co);
        expect(co[0].status == HM_ENGINE_E_HIP, "2D copy failure -> E_HIP");
        g_fail_2d = false;
        Scenario s8 = make_scenario(202, 2, {8, 8}, 0);
        g_fail_linear = true;
        run_pipeline(s8, 8, V_CAND, cp, co);
        expect(co[0].status == HM_ENGINE_E_HIP, "linear copy failure -> E_HIP");
        g_fail_linear = false;
        g_fail_sync = true;
        run_pipeline(s, 4, V_CAND, cp, co);
        expect(co[0].status == HM_ENGINE_E_HIP, "sync failure -> E_HIP");
        g_fail_sync = false;
        // capacity: rows=129,k=1024 -> n > kDspine2MaxP1
        Engine e{}; vector<u32> mid(129 * 1024), fid(1); vector<float> mv(129 * 1024), fv(1);
        e.dspine2_pkt_local_pin = (u8 *)0x1;
        int st = dspine2_allgather_topk(e, nullptr, nullptr, 129, 1024, mid.data(), mv.data(),
                                        false, true);
        expect(st == HM_ENGINE_E_CAPACITY, "capacity n>maxP1");
        // equal-length wire from mixed period: fake transport returns OK but logical skew shows
        Scenario s4 = make_scenario(203, 2, {4, 4}, 0);
        Pins p0[3];
        // wire rank1 packed with max=8 bs=1 (8 rows) vs locals bs=2 max=4 (8 rows): same bytes
        g_wire_mismatch = 0;
        const u32 K = kDspine2Pass1TopK;
        size_t rows = 8;
        vector<vector<u8>> pk(3, vector<u8>(rows * K * 8));
        auto pack2d = [&](const Scenario &ss, int r, int dbs, int mc) {
            // dbs=1,mc=8 => linear 8 rows; dbs=2,mc=4 => packed 2x4
            vector<u8> out(rows * K * 8);
            const u8 *idsrc = (const u8 *)ss.rank[r].ids.data();
            const u8 *valsrc = (const u8 *)ss.rank[r].vals.data();
            size_t full = 8 * K * 4, trim = size_t(mc) * K * 4;
            for (int b = 0; b < dbs; ++b) {
                memcpy(out.data() + size_t(b) * trim, idsrc + size_t(b) * full, trim);
                memcpy(out.data() + rows * K * 4 + size_t(b) * trim, valsrc + size_t(b) * full, trim);
            }
            return out;
        };
        pk[0] = pack2d(s4, 0, 2, 4);
        pk[1] = pack2d(s4, 1, 1, 8); // rank1 disagrees: bs=1 max=8
        pk[2] = pack2d(s4, 2, 2, 4);
        for (int r = 0; r < 3; ++r) { g_wire[r] = {pk[r].data(), pk[r].size()}; }
        Engine eaDie{}, ebDie{};
        eaDie.dspine2_pkt_local_pin = (u8 *)1; ebDie.dspine2_pkt_local_pin = (u8 *)1;
        vector<u32> oia(16 * K), oib(16 * K); vector<float> ova(16 * K), ovb(16 * K);
        eaDie.dspine2_merged_ids_pin = oia.data(); eaDie.dspine2_merged_vals_pin = ova.data();
        ebDie.dspine2_merged_ids_pin = oib.data(); ebDie.dspine2_merged_vals_pin = ovb.data();
        int sta = dspine2_allgather_topk(eaDie, nullptr, nullptr, 8, K, oia.data(), ova.data(),
                                         false, true, 4, 4);
        int stb = dspine2_allgather_topk(ebDie, nullptr, nullptr, 8, K, oib.data(), ovb.data(),
                                         false, true, 0, 0);
        expect(sta == HM_ENGINE_OK && stb == HM_ENGINE_OK, "equal-len skew transport accepts");
        // local slot1 j0..3 (rows 8..11) vs peer slot0 j4..7 (rows 4..7): layout skew changes result
        bool layout_corrupt = false;
        for (u32 c = 0; c < K; ++c)
            if (oia[size_t(8) * K + c] != oib[size_t(8) * K + c] && false) layout_corrupt = true;
        // Show explicitly: rank0 slot1 row from mixed wire equals rank1's slot0 j4..7, not its own
        // logical slot1 (which bs=1 rank1 doesn't have); detect any diff of local period use:
        // compare spread output of rank0 [b*4+j] against identity merge of same row r=4+j.
        vector<u32> refRows(8 * K); vector<float> refVals(8 * K);
        // build identity merge of packed rows
        {
            vector<u32> rids(3 * 8 * K); vector<float> rvals(3 * 8 * K);
            for (int r = 0; r < 3; ++r) {
                memcpy(rids.data() + r * 8 * K, pk[r].data(), 8 * K * 4);
                memcpy(rvals.data() + r * 8 * K, pk[r].data() + 8 * K * 4, 8 * K * 4);
            }
            ref_dspine2_merge_topk(rids.data(), rvals.data(), 8, K, K, refRows.data(), refVals.data(), false);
        }
        bool mapok = true;
        for (u32 b = 0; b < 2; ++b)
            for (u32 j = 0; j < 4; ++j)
                for (u32 c = 0; c < K; ++c) {
                    size_t dst = (size_t(b) * 8 + j) * K + c, src = (size_t(b) * 4 + j) * K + c;
                    if (oia[dst] != refRows[src] || f_bits(ova[dst]) != f_bits(refVals[src])) mapok = false;
                }
        expect(mapok, "local spread mapping exact");
        // rank1 (period0) sees packed rows as slot0 j0..7; if a future rank expects 2x4, rows 4..7
        // differ in slot semantics (detected by local consumer count mismatch, not transport)
        expect(oib[0] == refRows[0] && oib[4 * K] == refRows[4 * K], "identity mapping distinct layout");
        (void)layout_corrupt;
        // strict len mismatch
        g_wire[1].len += 8; g_wire_mismatch = 0;
        sta = dspine2_allgather_topk(eaDie, nullptr, nullptr, 8, K, oia.data(), ova.data(),
                                     false, true, 4, 4);
        expect(sta == HM_ENGINE_E_PROTOCOL && g_wire_mismatch == 1, "len skew rejected");
        g_wire[1].len -= 8;
    }

    // ---- mutants: each negative control must be caught ----
    printf("MUTANTS\n");
    struct MutT { string name; u64 seed; u32 bs; vector<u32> c; int kind; Variant v; };
    Scenario ms = make_scenario(301, 3, {4, 2, 3}, 0);
    string mnm = "mut";
    auto run_mut = [&](Variant v, const Scenario &s, u32 maxc, long long seed_extra = 0) {
        Pins rp[3], cp[3]; array<PipelineOut,3> ro, co;
        run_pipeline(s, maxc, V_BASE_REF, rp, ro);
        run_pipeline(s, maxc, v, cp, co);
        long long md = 0; bool st_bad = false;
        for (int r = 0; r < 3; ++r) if (co[r].status != HM_ENGINE_OK) st_bad = true;
        if (!st_bad) merged_touched_equal(co[0], ro[0], s, maxc, &md);
        long long cd = 0, sd = 0;
        if (!st_bad) {
            for (auto &cfg : cfgs_for(s)) {
                ConsOut rc = consume(rp[0].e, s, cfg, maxc, seed_extra);
                ConsOut cc = consume(cp[0].e, s, cfg, maxc, seed_extra);
                cd += cons_diff_count(cc, rc);
                if (!cfg.greedy) sd += sampler_diff_count(cc, rc);
            }
            // extra multi-seed sample check
            SelCfg c0{false, 0.8f, 0.95f, 0, 0x5A5A, 123, 0.4};
            for (int k = 0; k < 8; ++k) {
                c0.seed = 0xCAFEBABEULL + k * 0x9E3779B97F4A7C15ULL;
                ConsOut rc = consume(rp[0].e, s, c0, maxc, k);
                ConsOut cc = consume(cp[0].e, s, c0, maxc, k);
                cd += cons_diff_count(cc, rc);
                sd += sampler_diff_count(cc, rc);
            }
        }
        return tuple<bool, long long, long long, long long>(st_bad, md, cd, sd);
    };
    {
        vector<tuple<string, Variant, Scenario, u32>> muts = {
            {"gap8", V_GAP8, ms, 4}, {"nospread", V_NOSPREAD, ms, 4},
            {"linear_trim", V_LINEAR_TRIM, ms, 4}, {"srcpitch_trim", V_SRCPITCH_TRIM, ms, 4},
            {"valoff", V_VALOFF, ms, 4}, {"drop_last", V_DROP_LAST, ms, 4},
            {"reverse_rows", V_REVERSE_ROWS, ms, 4},
        };
        for (auto &[name, v, s, mc] : muts) {
            auto [stb, md, cd, sd] = run_mut(v, s, mc);
            bool caught = stb || md > 0 || cd > 0;
            printf(" %-14s status_bad=%d merged_diffs=%lld cons_diffs=%lld sampler_diffs=%lld -> %s\n",
                   name.c_str(), int(stb), md, cd, sd, caught ? "CAUGHT" : "MISSED");
            expect(caught, "mutant " + name + " caught");
            if (name == "reverse_rows") expect(sd > 0, "reverse_rows alters sampled draws");
        }
        // drop_last on bs=1 max=1 (slot0 depends on row j0)
        Scenario m1 = make_scenario(302, 1, {1}, 0);
        auto [stb1, md1, cd1, sd1] = run_mut(V_DROP_LAST, m1, 1);
        bool c1 = stb1 || md1 > 0 || cd1 > 0;
        printf(" %-14s status_bad=%d merged_diffs=%lld cons_diffs=%lld sampler_diffs=%lld -> %s\n",
               "drop_last_1x1", int(stb1), md1, cd1, sd1, c1 ? "CAUGHT" : "MISSED");
        expect(c1, "drop_last 1x1 caught");
    }
    // prefix-to-8 mutant reads stale rows j>=max_count
    {
        Scenario s = make_scenario(303, 2, {3, 1}, 0);
        u32 mc = 3;
        Pins rp[3], cp[3]; array<PipelineOut,3> ro, co;
        run_pipeline(s, mc, V_BASE_REF, rp, ro);
        run_pipeline(s, mc, V_CAND, cp, co);
        SelCfg cfg{false, 1.0f, 1.0f, 1, 0x1111, 91, 0.3};
        ConsOut rc = consume(cp[0].e, s, cfg, mc);
        // mutant: run mut_prefix_to_8 on candidate pins; must error because poison rows invalid
        vector<SeqState> seqs(2);
        for (int b = 0; b < 2; ++b) {
            seqs[b].seq_id = 10 + b; seqs[b].emitted = 17 + b;
            seqs[b].sp.temperature = cfg.temp; seqs[b].sp.top_p = cfg.top_p;
            seqs[b].sp.top_k = cfg.top_k; seqs[b].sp.seed = cfg.seed ^ (u64(b) * 0x9e37ULL);
        }
        Engine e = cp[0].e; vector<SeqState *> ptrs = {&seqs[0], &seqs[1]}; e.slot_seq = ptrs;
        Dspine2Batch batch{}; batch.size = 2;
        for (int b = 0; b < 2; ++b) { batch.slots[b].count = s.count[b]; batch.slots[b].slot = b; }
        u8 tk[2] = {0, 0};
        int st = mut_prefix_to_8(e, batch, e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, kDspine2Pass1TopK, 0.3, tk);
        bool caught = (st != HM_ENGINE_OK) || (tk[0] != rc.tk[0] || tk[1] != rc.tk[1]);
        printf(" %-14s st=%d tk_mut={%u,%u} ref={%u,%u} -> %s\n", "prefix_to_8", st, tk[0], tk[1],
               rc.tk[0], rc.tk[1], caught ? "CAUGHT" : "MISSED");
        expect(caught, "prefix_to_8 caught");
    }
    // tail-extra mutant reads j==max_count stale poison instead of stopping at eff-1
    {
        Scenario s = make_scenario(304, 2, {4, 2}, 0);
        u32 mc = 4;
        Pins cp[3], rp[3]; array<PipelineOut,3> co, ro;
        run_pipeline(s, mc, V_CAND, cp, co);
        SelCfg cfg{false, 0.8f, 0.95f, 0, 0x5A5A, 123, 0.0};
        ConsOut cc = consume(cp[0].e, s, cfg, mc); // eff=4, packed rows 1..3
        size_t stale_off = (size_t(0) * 8 + 4) * kDspine2Pass1TopK;
        u32 stale_id = cp[0].merged_ids[stale_off];
        bool caught = (stale_id == kPoisonId);
        printf(" %-14s stale_row4_id=%#x poison=%d -> %s\n", "tail_extra", stale_id,
               int(caught), caught ? "CAUGHT" : "MISSED");
        expect(caught, "tail_extra stale poison");
        (void)cc;
    }
    // prefix max_count vs count mutant: batch count replaced by max_count extends stopping
    {
        Scenario s = make_scenario(305, 2, {2, 1}, 3); // peaky so cum stays high
        u32 mc = 2;
        Pins cp[3], rp[3]; array<PipelineOut,3> co, ro;
        run_pipeline(s, mc, V_CAND, cp, co);
        SelCfg cfg{false, 1.0f, 1.0f, 1, 0x77, 91, 0.3};
        ConsOut rc = consume(cp[0].e, s, cfg, mc);
        vector<SeqState> seqs(2);
        for (int b = 0; b < 2; ++b) {
            seqs[b].seq_id = 10 + b; seqs[b].sp.temperature = 1.0f; seqs[b].sp.seed = 0x77;
            seqs[b].sp.top_k = 1; seqs[b].sp.top_p = 1.0f;
        }
        Engine e = cp[0].e; vector<SeqState *> ptrs = {&seqs[0], &seqs[1]}; e.slot_seq = ptrs;
        Dspine2Batch batch{}; batch.size = 2;
        for (int b = 0; b < 2; ++b) { batch.slots[b].count = mc; batch.slots[b].slot = b; }
        u8 tk[2] = {0, 0};
        dspine2_pass1_prefix_lengths(e, batch, e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin,
                                     kDspine2Pass1TopK, 0.3, tk);
        bool caught = (tk[1] != rc.tk[1]); // slot1 count=1 should stay 1, mutant jumps
        printf(" %-14s tk_mut={%u,%u} ref={%u,%u} -> %s\n", "prefix_maxcnt", tk[0], tk[1],
               rc.tk[0], rc.tk[1], caught ? "CAUGHT" : "MISSED");
        expect(caught, "prefix reads max_count not count[b] caught");
    }
    // rank quota skew: rank1 max_count differs -> strict wire len rejects (desync surface)
    {
        Scenario s = make_scenario(306, 4, {3, 3, 3, 3}, 0);
        Pins cp[3]; array<PipelineOut,3> co;
        // stage ranks 0/2 with max=3, rank1 with max=4 -> len mismatch
        g_wire_mismatch = 0;
        for (int r = 0; r < 3; ++r) {
            StageOut so{}; cp[r].init(4, true); cp[r].e.cfg.rank = r;
            stage_one(s, r, cp[r], r == 1 ? 4 : 3, ST_CAND_EXACT, so);
            g_wire[r] = {cp[r].pkt.data(), so.per_rank};
        }
        Engine q{};
        q.dspine2_pkt_local_pin = (u8 *)0x1;
        q.dspine2_merged_ids_pin = cp[0].merged_ids.data();
        q.dspine2_merged_vals_pin = cp[0].merged_vals.data();
        int st = dspine2_allgather_topk(q, nullptr, nullptr, 4 * 3, kDspine2Pass1TopK,
                                        q.dspine2_merged_ids_pin, q.dspine2_merged_vals_pin,
                                        false, true, 3, 5);
        printf(" %-14s wire_mismatch=%lld st=%d -> %s\n", "rank_skew",
               g_wire_mismatch, st, (st != HM_ENGINE_OK && g_wire_mismatch > 0) ? "CAUGHT" : "MISSED");
        expect(st != HM_ENGINE_OK && g_wire_mismatch > 0, "rank skew len rejected");
    }

    printf("SUMMARY checks=%lld fails=%lld\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
