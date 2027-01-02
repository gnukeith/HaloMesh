/* hm_mtp_bridge.hpp -- Y01 isolated CPU prototype: native-MTP bridge after a
 * corrected token.
 *
 * Scope: this is a state-machine prototype, not a model. It reproduces the
 * proposal/verify/correct/rollback laws of reference-v8/kernels so that the
 * post-rejection readiness rules can be falsified with fixtures. Every
 * "model" inside (target distribution, MTP trunk, block drafter, RNG) is a
 * deterministic stand-in. No acceptance rate, latency or tok/s is claimed.
 *
 * Source bindings (reference-v8/kernels/runtime/src):
 *   kWindow/kMtpStages/kMtpBlock/kDspine2Rows/kDflyRows/kLayers
 *       runtime_internal.hpp:59,138,69,72,71,36
 *   DraftGroup::Slot::window()/key()   runtime_internal.hpp:722-733
 *   k_draft_metadata / k_draft_context runtime_ops.hip:1972,1980
 *   mtp_seed committed_only            spec.cpp:250-322
 *   dspark_draft_batch trunk+Markov    spec.cpp:354-660
 *   verify_one_row accept/correct      forward.cpp:3113-3205
 *   spec_valid_rows / rollback         runtime_internal.hpp:1671, forward.cpp:3240
 *   draft_cap / observe / backed_off   runtime_internal.hpp:626-678
 */
#ifndef HM_MTP_BRIDGE_HPP
#define HM_MTP_BRIDGE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hmb {

/* ------------------------- source-bound constants ------------------------ */
constexpr int kVocab = 8;            /* fixture stand-in for kVocab = 129280 */
constexpr uint32_t kNoiseToken = 7;  /* stand-in for kNoiseToken = 128799  */
constexpr int kWindow = 128;         /* runtime_internal.hpp:59           */
constexpr int kMtpStages = 3;        /* runtime_internal.hpp:138          */
constexpr int kMtpBlock = 5;         /* runtime_internal.hpp:69           */
constexpr int kDspine2Rows = 8;      /* runtime_internal.hpp:72           */
constexpr int kDflyRows = 6;         /* runtime_internal.hpp:71           */
constexpr int kMaxDraftBlock = 8;    /* runtime_internal.hpp:105          */
constexpr int kLayers = 40;          /* runtime_internal.hpp:36           */
constexpr float kDraftBackoffEma = 1.25f;
constexpr int kDraftBackoffRejects = 3;
constexpr int kDraftProbeSteps = 4;

enum Status { kOk = 0, kProtocol = 1, kCapacity = 2 };

/* ------------------------------- hashing -------------------------------- */
/* Stand-in for the engine's mix64/Rng. The prototype tests the sampling LAW,
 * never bit-parity with the engine's generator. */
inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { s = mix64(s); return s; }
    double uniform01() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

/* --------------------------- fixture target ----------------------------- */
/* A deterministic pseudo-target. Row distribution depends on the prefix that
 * includes the row's own input token, exactly like a causal target. */
struct Target {
    static uint64_t step_ctx(uint64_t ctx, uint32_t token) {
        return mix64(ctx * 0x100000001b3ULL ^ (uint64_t(token) + 1));
    }
    static void logits(uint64_t ctx, double *out) {
        for (int t = 0; t < kVocab; ++t) {
            uint64_t h = mix64(ctx ^ (uint64_t(t) * 0x9e3779b97f4a7c15ULL));
            out[t] = double(h & 0xffffu) / 65536.0 * 4.0 - 2.0;
        }
    }
    /* Softmax with the sequence temperature; no top-k/top-p in the fixture. */
    static void dist(uint64_t ctx, double temperature, double *p) {
        double l[kVocab];
        logits(ctx, l);
        double z = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            const double v = temperature > 0.0 ? l[t] / temperature : l[t];
            p[t] = std::exp(v);
            z += p[t];
        }
        for (int t = 0; t < kVocab; ++t) p[t] /= z;
    }
    static uint32_t argmax(uint64_t ctx) {
        double l[kVocab];
        logits(ctx, l);
        int best = 0;
        for (int t = 1; t < kVocab; ++t)
            if (l[t] > l[best]) best = t;
        return uint32_t(best);
    }
    /* Hidden state of one target row at layers 37/38/39, as a fingerprint. */
    static uint64_t hidden(uint64_t ctx) { return mix64(ctx ^ 0xABCDEF0123456789ULL); }
};

inline void softmax(const double *logits, double temperature, double *p) {
    double z = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        p[t] = std::exp(temperature > 0.0 ? logits[t] / temperature : logits[t]);
        z += p[t];
    }
    for (int t = 0; t < kVocab; ++t) p[t] /= z;
}

/* ------------------------------ MTP ring -------------------------------- */
/* Mirrors e.mtp_ring: [stages][kWindow][kKVDim], indexed by pos & 127
 * (k_ring_scatter, runtime_ops.hip:2010). The stored position is kept so an
 * aliased read is detectable instead of silent. */
struct Ring {
    struct Entry {
        bool valid = false;
        uint32_t pos = 0;
        uint64_t kv = 0;
    };
    Entry e[kMtpStages][kWindow];
    uint32_t aliased_reads = 0;   /* reads whose stored pos != requested pos */
    uint32_t missing_reads = 0;

    void scatter(int stage, uint32_t pos, uint64_t kv) {
        e[stage][pos & (kWindow - 1)] = {true, pos, kv};
    }
    /* Reads slot (pos & 127) exactly as the kernel would; reports aliasing. */
    uint64_t read(int stage, uint32_t pos) {
        Entry &en = e[stage][pos & (kWindow - 1)];
        if (!en.valid) { ++missing_reads; return 0; }
        if (en.pos != pos) { ++aliased_reads; return en.kv; }
        return en.kv;
    }
};

/* ------------------------- draft batch geometry ------------------------- */
/* Mirrors DraftGroup::Slot (runtime_internal.hpp:722-733). */
struct Slot {
    unsigned base = 0, count = 0, anchor = 0, slot = 0, pos = 0;
    unsigned window() const { return pos < unsigned(kWindow) ? pos : unsigned(kWindow); }
    unsigned key(unsigned column) const {
        const unsigned n = window();
        if (column < n) return (pos - n + column) % kWindow;
        return column < n + count ? unsigned(kWindow) + column - n : UINT32_MAX;
    }
};

/* ------------------------------ proposals ------------------------------- */
using Dist = std::array<double, kVocab>;

struct Proposal {
    std::vector<uint32_t> tokens;      /* depth 0..m-1                     */
    std::vector<Dist> q;               /* per depth, empty when deterministic */
    bool deterministic = true;
    uint64_t freeze = 0;               /* hash of the pre-reveal state only  */
    uint32_t window_reads = 0;
};

/* The DSpark-shaped native-MTP proposer: one trunk pass over \`count\` rows
 * (row 0 = anchor, rows >= 1 = kNoiseToken, all noncausal keys), then a
 * sequential Markov head chain. Same law as dspark_draft_batch; the bridge
 * reuses this function unchanged so the draft law cannot drift. */
struct MtpProposer {
    uint64_t salt = 0x4D54505F42524944ULL; /* "MTP_BRID" */

    uint64_t window_fp(Ring &ring, const Slot &s, uint32_t *reads) const {
        const unsigned n = s.window();
        uint64_t fp = 0;
        for (unsigned c = 0; c < n; ++c) {
            const uint32_t p = s.pos - n + c;
            for (int st = 0; st < kMtpStages; ++st)
                fp = mix64(fp ^ ring.read(st, p) ^ (uint64_t(st) << 40) ^ p);
            if (reads) ++*reads;
        }
        return fp;
    }
    uint64_t block_fp(const Slot &s) const {
        uint64_t fp = 0;
        for (unsigned i = 0; i < s.count; ++i) {
            const uint32_t tok = i ? kNoiseToken : s.anchor;
            fp = mix64(fp ^ (uint64_t(tok) << 32) ^ (s.pos + i));
        }
        return fp;
    }
    static double head_logit(uint64_t row, int t) {
        return double(mix64(row ^ (uint64_t(t) * 0x2545F4914F6CDD1DULL)) & 0xffffu) / 65536.0 * 4.0 - 2.0;
    }
    static double markov_logit(uint32_t prev, int t) {
        const uint64_t h = mix64((uint64_t(prev) + 1) * 0x51ed270b1ce4e5b9ULL);
        return double(mix64(h ^ (uint64_t(t) * 0x9e3779b97f4a7c15ULL)) & 0xffffu) / 65536.0 * 2.0 - 1.0;
    }

    /* \`state\` carries no target continuation: the proposal is causal by
     * construction. \`reveal\` is never passed to this function. */
    Status propose(Ring &ring, const Slot &s, double temperature, bool greedy,
                   uint64_t draft_seed, uint64_t step_id, uint64_t seq_id,
                   uint64_t emitted, Proposal &out) const {
        out = {};
        if (!s.count || s.count > unsigned(kMtpBlock)) return kCapacity;
        uint32_t reads = 0;
        const uint64_t wfp = window_fp(ring, s, &reads);
        const uint64_t bfp = block_fp(s);
        out.window_reads = reads;
        out.freeze = mix64(wfp ^ bfp ^ salt ^ s.anchor ^ (uint64_t(s.pos) << 20) ^ s.count);
        std::vector<uint64_t> row(s.count);
        for (unsigned i = 0; i < s.count; ++i) {
            const uint32_t tok = i ? kNoiseToken : s.anchor;
            row[i] = mix64(wfp ^ bfp ^ salt ^ (uint64_t(tok) << 32) ^ (s.pos + i));
        }
        out.tokens.resize(s.count);
        out.q.clear();
        out.deterministic = greedy;
        for (unsigned d = 0; d < s.count; ++d) {
            const uint32_t prev = d ? out.tokens[d - 1] : s.anchor;
            double l[kVocab];
            for (int t = 0; t < kVocab; ++t) l[t] = head_logit(row[d], t) + markov_logit(prev, t);
            if (greedy) {
                int best = 0;
                for (int t = 1; t < kVocab; ++t)
                    if (l[t] > l[best]) best = t;
                out.tokens[d] = uint32_t(best);
            } else {
                Dist q{};
                softmax(l, temperature, q.data());
                Rng rng(mix64(draft_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                              (seq_id << 32) ^ (emitted * 131u + 1000u + d)));
                double u = rng.uniform01(), acc = 0.0;
                uint32_t pick = kVocab - 1;
                for (int t = 0; t < kVocab; ++t) { acc += q[t]; if (u < acc) { pick = uint32_t(t); break; } }
                out.tokens[d] = pick;
                out.q.push_back(q);
            }
        }
        return kOk;
    }
};

/* Control: the "full expensive drafter" path. Different trunk, same
 * interface, same q-recording law. Its cost is modelled, not measured. */
struct BlockProposer {
    uint64_t salt = 0x424C4F434B5F4452ULL; /* "BLOCK_DR" */
    Status propose(Ring &ring, const Slot &s, double temperature, bool greedy,
                   uint64_t draft_seed, uint64_t step_id, uint64_t seq_id,
                   uint64_t emitted, Proposal &out) const {
        out = {};
        if (!s.count || s.count > unsigned(kMaxDraftBlock)) return kCapacity;
        const unsigned n = s.window();
        uint64_t fp = 0;
        for (unsigned c = 0; c < n; ++c) {
            const uint32_t p = s.pos - n + c;
            for (int st = 0; st < kMtpStages; ++st)
                fp = mix64(fp ^ ring.read(st, p) ^ (uint64_t(st) << 40) ^ p);
        }
        out.window_reads = n;
        out.freeze = mix64(fp ^ salt ^ s.anchor ^ (uint64_t(s.pos) << 20) ^ s.count);
        out.tokens.resize(s.count);
        out.q.clear();
        out.deterministic = greedy;
        for (unsigned d = 0; d < s.count; ++d) {
            const uint32_t prev = d ? out.tokens[d - 1] : s.anchor;
            const uint64_t row = mix64(fp ^ salt ^ (uint64_t(prev) << 32) ^ (s.pos + d));
            double l[kVocab];
            for (int t = 0; t < kVocab; ++t)
                l[t] = MtpProposer::head_logit(row, t) + MtpProposer::markov_logit(prev, t);
            if (greedy) {
                int best = 0;
                for (int t = 1; t < kVocab; ++t)
                    if (l[t] > l[best]) best = t;
                out.tokens[d] = uint32_t(best);
            } else {
                Dist q{};
                softmax(l, temperature, q.data());
                Rng rng(mix64(draft_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                              (seq_id << 32) ^ (emitted * 131u + 1000u + d)));
                double u = rng.uniform01(), acc = 0.0;
                uint32_t pick = kVocab - 1;
                for (int t = 0; t < kVocab; ++t) { acc += q[t]; if (u < acc) { pick = uint32_t(t); break; } }
                out.tokens[d] = pick;
                out.q.push_back(q);
            }
        }
        return kOk;
    }
};

/* ------------------------------ sequence -------------------------------- */
struct Seq {
    std::vector<uint32_t> rows;    /* committed input tokens, positions 0..processed-1 */
    uint32_t processed = 0;
    uint32_t emitted = 0;
    uint32_t anchor = 0;           /* last emitted token, not yet a row          */
    uint64_t ctx = 0x1234567;      /* running prefix hash over rows              */
    uint64_t seq_id = 1;
    uint64_t seed = 0xC0FFEE;
    double temperature = 0.0;
    float ema_accept = 3.f;
    uint16_t reject_streak = 0, backoff_steps = 0;
    bool just_rejected = false;
    Ring ring;

    uint64_t ctx_after(uint32_t token) const { return Target::step_ctx(ctx, token); }
    /* Mirrors SeqState::backed_off / observe / draft_cap. */
    bool backed_off() const {
        return reject_streak >= kDraftBackoffRejects ||
               (reject_streak && ema_accept < kDraftBackoffEma);
    }
    void observe(unsigned rows, unsigned emitted_now) {
        if (rows <= 1) {
            if (backed_off() && backoff_steps < UINT16_MAX) ++backoff_steps;
            return;
        }
        const bool accepted_any = emitted_now > 1;
        if (accepted_any) { reject_streak = 0; backoff_steps = 0; }
        else { if (reject_streak < UINT16_MAX) ++reject_streak; backoff_steps = 0; }
        if (rows == 2 && emitted_now == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f * (float(emitted_now) - ema_accept);
        if (accepted_any && ema_accept < kDraftBackoffEma) ema_accept = kDraftBackoffEma;
    }
    uint32_t draft_cap(unsigned active, bool adaptive, unsigned max_active = 3,
                       unsigned multi_k = 2) const {
        if (!adaptive || active <= 1) return 512u;   /* kSpecMaxDrafts */
        const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);
        if (!limit) return 0u;
        if (backed_off()) return probe_due ? 1u : 0u;
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }
};

/* ------------------------------ verify law ------------------------------ */
/* Mirrors forward.cpp verify_one_row: greedy compare, one-hot proposal, or
 * exact rejection sampling; the last row is a pure target bonus row. */
struct VerifyResult {
    std::vector<uint32_t> emitted;
    uint32_t accepted_drafts = 0;
    Status status = kOk;
};

struct VerifyTrace {           /* per row, for the replay oracle */
    bool proposal_row = false;
    bool accepted = false;
    double u = -1.0;           /* accept uniform, -1 when unused */
    uint32_t token = 0;
};

inline uint32_t sample_from(const double *p, Rng &rng) {
    const double u = rng.uniform01();
    double acc = 0.0;
    for (int t = 0; t < kVocab; ++t) { acc += p[t]; if (u < acc) return uint32_t(t); }
    return kVocab - 1;
}

/* \`p_rows\` are the target distributions of the V verify rows (row r's prefix
 * includes its own input token). \`q\` has V-1 entries or is empty when the
 * proposal is deterministic. */
inline VerifyResult verify_rows(const std::vector<uint32_t> &drafts,
                                const std::vector<Dist> &p_rows,
                                const std::vector<Dist> &q, bool deterministic,
                                bool greedy_target, uint64_t seed, uint64_t step_id,
                                uint64_t seq_id, uint64_t emitted_base,
                                std::vector<VerifyTrace> *trace = nullptr) {
    VerifyResult out;
    const uint32_t count = uint32_t(p_rows.size());
    if (count == 0 || drafts.size() + 1 != count) { out.status = kProtocol; return out; }
    for (uint32_t r = 0; r < count; ++r) {
        VerifyTrace tr{};
        tr.proposal_row = r + 1 < count;
        const Dist &p = p_rows[r];
        if (greedy_target) {
            /* Greedy target: emit the target's own argmax. We recompute it from
             * the row's distribution, which is exactly what the engine reads. */
            int best = 0;
            for (int t = 1; t < kVocab; ++t)
                if (p[t] > p[best]) best = t;
            tr.token = uint32_t(best);
            tr.accepted = tr.proposal_row && tr.token == drafts[r];
            if (tr.proposal_row && !tr.accepted) {
                out.emitted.push_back(tr.token);
                if (trace) trace->push_back(tr);
                break;
            }
            out.emitted.push_back(tr.token);
            if (trace) trace->push_back(tr);
            if (tr.proposal_row) ++out.accepted_drafts;
            continue;
        }
        Rng vrng(mix64(seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (seq_id << 32) ^
                       uint64_t(emitted_base + r) ^ 0xD1B54A32D192ED03ULL));
        if (!tr.proposal_row) {                 /* bonus row: pure target */
            tr.token = sample_from(p.data(), vrng);
            tr.accepted = false;
            out.emitted.push_back(tr.token);
            if (trace) trace->push_back(tr);
            continue;
        }
        const uint32_t d = drafts[r];
        if (d >= uint32_t(kVocab)) { out.status = kProtocol; return out; }
        double qd = 1.0;
        if (!deterministic) {
            if (q.size() < r + 1) { out.status = kProtocol; return out; }
            qd = q[r][d];
            if (!(qd > 0.0 && qd <= 1.0)) { out.status = kProtocol; return out; }
        }
        tr.u = vrng.uniform01();
        if (tr.u * qd < p[d]) {                  /* accept */
            tr.token = d;
            tr.accepted = true;
            ++out.accepted_drafts;
        } else {                                  /* residual correction */
            double resid[kVocab];
            double z = 0.0;
            for (int t = 0; t < kVocab; ++t) {
                const double qv = deterministic ? (t == int(d) ? 1.0 : 0.0) : q[r][t];
                const double rv = p[t] > qv ? p[t] - qv : 0.0;
                resid[t] = rv;
                z += rv;
            }
            if (!(z > 0.0) || !std::isfinite(z)) { out.status = kProtocol; return out; }
            for (int t = 0; t < kVocab; ++t) resid[t] /= z;
            tr.token = sample_from(resid, vrng);
            tr.accepted = false;
        }
        out.emitted.push_back(tr.token);
        if (trace) trace->push_back(tr);
        if (!tr.accepted) break;
    }
    return out;
}

/* ------------------------------ rollback -------------------------------- */
inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {
    uint32_t v = emitted;
    if (v == 0) v = 1;
    if (v > rows) v = rows;
    return v;
}

/* Mirrors mtp_seed: scatter exactly the committed rows. \`seed_all\` is the
 * negative control (seeding the batch before verification is known). */
inline void commit_rows(Seq &s, const std::vector<uint32_t> &batch_inputs,
                        uint32_t p0, uint32_t valid_rows, bool seed_all) {
    const uint32_t n = seed_all ? uint32_t(batch_inputs.size()) : valid_rows;
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t tok = batch_inputs[r];
        const uint64_t ctx = s.ctx_after(tok);
        const uint64_t h = Target::hidden(ctx);
        for (int st = 0; st < kMtpStages; ++st)
            s.ring.scatter(st, p0 + r, mix64(h ^ (uint64_t(st + 1) * 0x1234567ULL)));
        if (r < valid_rows) { s.rows.push_back(tok); s.ctx = ctx; }
    }
    s.processed += valid_rows;
}

/* ------------------------------ cost model ------------------------------ */
/* Shape and constants from cycle/a01/hm_continue.hpp (Q16, dimensionless,
 * offline calibrated; that header states "Nothing here is measured"). One
 * round pays a fixed step, a fixed draft trunk, one shared tail step per extra
 * depth, one marginal verify row per row, and one rollback per rejected row.
 *
 * The native-MTP trunk is a single pass over its rows with no per-depth tail
 * step (dspark_draft_batch runs kMtpStages over all rows once, then a cheap
 * sequential Markov head). Its cost relative to the reference drafter is
 * unknown in this lane, so it is carried as parameters, never as a number.
 * Solo stream only: a01 scales the per-slot terms with the stream count. */
struct Cost {
    double step = 65536.0;   /* fixed per engine step, shared         */
    double tr0 = 3277.0;     /* draft trunk, fixed per step           */
    double tr = 1311.0;      /* draft trunk, per offered row          */
    double tail = 6554.0;    /* one shared tail step, paid once       */
    double v = 6554.0;       /* marginal cost of one extra verify row */
    double rb = 1311.0;      /* rollback per rejected row             */
};
struct ProposerCost {
    double tr0 = 3277.0, tr = 1311.0, tail = 6554.0, markov = 0.0;
};
/* E[tokens] for a per-depth conditional acceptance vector a[0..m-1]. */
inline double expected_tokens(const std::vector<double> &a) {
    double s = 1.0, r = 1.0;
    for (double ad : a) { s *= ad; r += s; }
    return r;
}
inline double expected_rejects(const std::vector<double> &a) {
    double s = 1.0, rej = 0.0;
    for (double ad : a) { s *= ad; rej += 1.0 - s; }
    return rej;
}
/* A round with no proposal pays no draft trunk at all. */
inline double round_cost(const Cost &c, const ProposerCost &p, unsigned m, double rejected) {
    const double draft = m ? p.tr0 + p.tail * double(m - 1u) + p.tr * double(m) +
                             p.markov * double(m)
                           : 0.0;
    return c.step + draft + c.v * double(m + 1u) + c.rb * rejected;
}
inline double no_spec_cost(const Cost &c) { return c.step + c.v; }
inline double rate(const Cost &c, const ProposerCost &p, const std::vector<double> &a) {
    return expected_tokens(a) /
           round_cost(c, p, unsigned(a.size()), expected_rejects(a));
}

}  // namespace hmb

#endif /* HM_MTP_BRIDGE_HPP */
