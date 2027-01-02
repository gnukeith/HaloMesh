// MA16 · exact way to spend one useful target pass at eight sessions.
// L2 simulation + L3 host dispatch. No model, no device, no network.
// Production predicates transcribed from V = review/reference-v8/kernels/runtime/src
// and H = review/reference-v8/control-plane/src. Line cites in comments.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// ---- V constants, runtime_internal.hpp:86,102,110,123-130,190 ---------------
static constexpr uint32_t kDspine2HybridMaxRows = 16;
static constexpr uint32_t kMaxDraftBlock = 8;
static constexpr uint32_t kSpecBatchRows = 576;
static constexpr uint32_t kSpecMaxDrafts = 512;
static constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;
static constexpr float kDraftBackoffEma = 1.25f;
static constexpr unsigned kDraftBackoffRejects = 3;
static constexpr uint16_t kDraftProbeSteps = 4;
static constexpr uint32_t kVocab = 129280;
static constexpr uint32_t kHistoryCap = 65536;
static constexpr uint32_t kSpecCompMaxRows = kSpecBatchRows;
static constexpr uint32_t kDefaultSuffixLimit = 128, kDefaultSuffixMin = 4;

static inline uint64_t mix64(uint64_t x) {   // forward.cpp:496
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---- TokenHistory, runtime_internal.hpp:469-485 + spec.cpp:960-974 ----------
struct TokenHistory {
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint64_t key = 0;
    TokenHistory() : tokens(kHistoryCap, 0u), previous(kHistoryCap, 0u),
                     latest(kHistoryCap, 0u) {}
    uint32_t at(uint32_t pos) const { return tokens[pos % kHistoryCap]; }
    void append(uint32_t token) {
        const uint32_t pos = end, slot = pos % kHistoryCap;
        tokens[slot] = token;
        ++end;
        constexpr uint64_t p = 131071;
        key = key * p + token;
        if (pos - begin >= 4) key -= uint64_t(at(pos - 4)) * (p * p * p * p);
        if (pos - begin < 3) return;
        uint32_t &head = latest[mix64(key) % kHistoryCap];
        previous[slot] = head;
        head = end;
    }
};

// ---- ngram_draft, spec.cpp:976-998 (source exposed for the norepeat arm) ----
static uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit,
                            uint32_t minimum, uint32_t *source_out = nullptr) {
    if (!limit || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = std::max(h.begin, h.end > kHistoryCap ? h.end - kHistoryCap : 0u);
    uint32_t best = 0, source = 0, p = h.end;
    for (int probe = 0; probe < 64; ++probe) {
        p = h.previous[(p - 1) % kHistoryCap];
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) ++n;
        if (n >= minimum && (n > best || (n == best && h.end - source < limit))) {
            best = n; source = p;
            if (best == 12 && h.end - source >= limit) break;
        }
    }
    if (!best) return 0;
    const uint32_t cap = best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u;
    const uint32_t count = std::min({limit, cap, h.end - source});
    for (uint32_t j = 0; j < count; ++j) drafts[j] = h.at(source + j);
    if (source_out) *source_out = source;
    return count;
}

// ---- SeqState adaptive fields, runtime_internal.hpp:626-678 -----------------
struct Seq {
    TokenHistory hist;
    uint32_t slot = 0, seq_id = 0, processed = 0, emitted = 0;
    float ema_accept = 3.f;
    bool suffix_hit = false;
    uint16_t reject_streak = 0, backoff_steps = 0;
    std::vector<uint32_t> pending_drafts;
    uint32_t pending_draft_count = 0;
    bool pending_q_deterministic = false;
    std::vector<uint32_t> used_sources;      // norepeat arm only
    bool backed_off() const {
        return reject_streak >= kDraftBackoffRejects ||
               (reject_streak && ema_accept < kDraftBackoffEma);
    }
    void observe(unsigned rows, unsigned emitted_now) {
        if (rows <= 1) { if (backed_off() && backoff_steps < UINT16_MAX) ++backoff_steps; return; }
        const bool accepted_any = emitted_now > 1;
        if (accepted_any) { reject_streak = 0; backoff_steps = 0; }
        else { if (reject_streak < UINT16_MAX) ++reject_streak; backoff_steps = 0; }
        if (rows == 2 && emitted_now == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f * (float(emitted_now) - ema_accept);
        if (accepted_any && ema_accept < kDraftBackoffEma) ema_accept = kDraftBackoffEma;
    }
    uint32_t draft_cap(unsigned active, bool adaptive, unsigned max_active,
                       unsigned multi_k) const {
        if (!adaptive || active <= 1) return kSpecMaxDrafts;
        const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;
        if (suffix_hit) {
            if (backed_off()) return probe_due ? 1u : 0u;
            return active <= max_active ? kSpecMaxDrafts : 16u;
        }
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);
        if (!limit) return 0u;
        if (backed_off()) return probe_due ? 1u : 0u;
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }
};

// ---- allocate_drafts, spec.cpp:1096-1117 -------------------------------------
struct DraftQuota { unsigned limit = 0, granted = 0; float weight = 1.f; };
static void allocate_drafts(std::vector<DraftQuota> &slots, unsigned budget) {
    unsigned demand = 0;
    for (auto &s : slots) demand += s.limit;
    if (demand <= budget) { for (auto &s : slots) s.granted = s.limit; return; }
    for (auto &s : slots) { s.granted = s.limit && budget; budget -= s.granted; }
    while (budget) {
        DraftQuota *best = nullptr;
        for (auto &s : slots) {
            if (s.granted == s.limit) continue;
            if (!best || s.weight * (1 + best->granted) > best->weight * (1 + s.granted)) best = &s;
        }
        if (!best) break;
        ++best->granted; --budget;
    }
}

// ---- spec_verify_plan, spec.cpp:202-216 --------------------------------------
struct VerifyPlan { uint32_t rows = 0, drafts = 0; };
static VerifyPlan spec_verify_plan(uint32_t pending, uint32_t emitted, uint32_t max_tokens) {
    VerifyPlan out;
    const uint32_t K = std::min<uint32_t>(pending, kSpecMaxDrafts);
    const uint32_t out_rem = max_tokens == 0 ? kSpecMaxRows
                            : (emitted < max_tokens ? max_tokens - emitted : 0u);
    const uint32_t V = std::min({K + 1u, kSpecMaxRows, out_rem, 1000000u});
    out.rows = V; out.drafts = V > 0 ? V - 1u : 0u;
    return out;
}

// ---- held-out synthetic target ------------------------------------------------
enum Kind { CODE_NOVEL, EDIT, PROSE, REASONING };
static uint32_t repeat_permille(Kind k) {
    switch (k) { case CODE_NOVEL: return 120; case EDIT: return 850;
                 case PROSE: return 450; default: return 200; }
}
struct Session {
    Kind kind; uint32_t id; uint64_t seed;
    std::vector<uint32_t> gt, motif;
    std::unordered_map<uint64_t, uint32_t> drafter;   // frozen 4-gram table
    uint32_t prefix_len = 0;
};
static uint64_t key4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint64_t k = 1469598103934665603ULL;
    for (uint32_t t : {a, b, c, d}) { k ^= t; k *= 1099511628211ULL; }
    return k;
}
static uint32_t gen_token(const Session &s, uint32_t i) {
    const uint64_t burst = mix64(s.seed ^ (uint64_t(i / 16) * 0x9e3779b97f4a7c15ULL));
    if ((burst % 1000u) < repeat_permille(s.kind)) return s.motif[i % s.motif.size()];
    return uint32_t(mix64(s.seed ^ (uint64_t(i) << 8) ^ 0xABCDEFULL) % kVocab);
}
static void target_p(const Session &s, uint32_t pos, uint32_t out[4], double w[4]) {
    out[0] = s.gt[pos];
    for (int j = 1; j < 4; ++j)
        out[j] = uint32_t(mix64(s.seed ^ (uint64_t(pos) << 4) ^ uint64_t(j)) % kVocab);
    w[0] = 0.85; w[1] = w[2] = w[3] = 0.05;
}
// Q is frozen: it reads only the committed prefix and a fixed table.
static double g_oracle = 0.0;   // ASSUMED drafter generalization rate, swept not measured
static void drafter_q(const Session &s, uint64_t last4, uint32_t out[4], double w[4],
                      uint32_t gt_next = UINT32_MAX) {
    auto it = s.drafter.find(last4);
    out[0] = (it != s.drafter.end()) ? it->second
                                     : uint32_t(mix64(last4 ^ 0xFEEDULL) % kVocab);
    // Modelled generalization: a frozen Bernoulli on the committed prefix only.
    // ORACLE-ASSUMED. This is an assumption about drafter quality, never a measurement.
    if (it == s.drafter.end() && gt_next != UINT32_MAX) {
        const double u = double(mix64(last4 ^ 0xA11CEULL) >> 11) * 0x1p-53;
        if (u < g_oracle) out[0] = gt_next;
    }
    for (int j = 1; j < 4; ++j) out[j] = uint32_t(mix64(last4 + uint64_t(j) * 7919u) % kVocab);
    w[0] = 0.70; w[1] = w[2] = w[3] = 0.10;
}
static double mass_of(const uint32_t ids[4], const double w[4], uint32_t d) {
    for (int j = 0; j < 4; ++j) if (ids[j] == d) return w[j];
    return 0.0;
}

// ---- arms ---------------------------------------------------------------------
struct Arm {
    const char *name;
    bool spec_enabled;   // H HALOMESH_SPEC_ENABLED, main.rs:292 default false
    unsigned max_active; // V spec_max_active
    unsigned multi_k;    // V spec_multi_k
    bool learned;        // learned proposal path allowed
    bool best2;          // top-two Q ranks instead of raw Q sampling
    bool rotate;         // rival: stateless suffix on a rotating subset
    bool norepeat;       // no repeated proposal source
    unsigned subset;
};
enum Source { SRC_NONE, SRC_LEARNED, SRC_SUFFIX };

struct Metrics {
    uint64_t steps = 0, rows = 0, draft_rows = 0, q_bytes_peak = 0, commits = 0;
    uint64_t offered = 0, realized = 0, accepted = 0, rejected = 0, discarded = 0;
    double time_s = 0.0, rows_per_step_sum = 0.0;
    uint32_t rows_per_step_max = 0;
    std::vector<uint32_t> committed;
    std::vector<std::vector<double>> deliver_t;
    std::vector<uint64_t> stream_hash;
    uint64_t src_count[3] = {0, 0, 0};
    uint64_t resident_bytes = 0;
    uint64_t gt_mismatch = 0;
};
struct Cost { double t_fixed, t_row, t_draft_row, t_q_byte; };

static uint64_t hash_stream(const std::vector<uint32_t> &v) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t t : v) { h ^= t; h *= 1099511628211ULL; }
    return h;
}

static Metrics run_arm(const Arm &arm, const std::vector<Session> &sessions,
                       uint32_t gen_tokens, bool sampled, uint64_t row_budget,
                       const Cost &cost, uint64_t base_seed, uint64_t *elig) {
    const size_t n = sessions.size();
    std::vector<Seq> seqs(n);
    for (size_t i = 0; i < n; ++i) {
        seqs[i].slot = uint32_t(i); seqs[i].seq_id = uint32_t(i);
        seqs[i].pending_drafts.assign(kSpecCompMaxRows, 0u);
        for (uint32_t j = 0; j < sessions[i].prefix_len; ++j)
            seqs[i].hist.append(sessions[i].gt[j]);
        seqs[i].processed = sessions[i].prefix_len;
    }
    Metrics m;
    m.committed.assign(n, 0u);
    m.deliver_t.assign(n, {});
    m.stream_hash.assign(n, 0ull);
    std::vector<std::vector<uint32_t>> streams(n);
    uint64_t step_id = 0, cursor = 0;

    while (m.rows < row_budget) {
        ++step_id;
        const unsigned active = unsigned(n);              // all eight active, always
        std::vector<uint32_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = uint32_t(i);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (m.committed[a] != m.committed[b]) return m.committed[a] < m.committed[b];
            return ((a + n - cursor) % n) < ((b + n - cursor) % n);
        });
        std::vector<char> in_subset(n, 1);
        if (arm.rotate)
            for (size_t i = 0; i < n; ++i) in_subset[i] = 0;
        if (arm.rotate)
            for (unsigned j = 0; j < arm.subset && j < n; ++j) in_subset[order[j]] = 1;

        std::vector<DraftQuota> quotas(n);
        std::vector<Source> src(n, SRC_NONE);
        for (size_t i = 0; i < n; ++i) {
            Seq &s = seqs[i];
            s.pending_draft_count = 0; s.pending_q_deterministic = false; s.suffix_hit = false;
            if (!arm.spec_enabled) { ++elig[0]; continue; }      // sp.flags & 1 == 0
            const uint32_t remaining = gen_tokens > m.committed[i] ? gen_tokens - m.committed[i] : 0u;
            if (!remaining) { ++elig[0]; continue; }
            const uint32_t pos = sessions[i].prefix_len + m.committed[i];
            uint32_t source = 0;
            uint32_t cnt = ngram_draft(s.hist, s.pending_drafts.data(), kDefaultSuffixLimit,
                                       kDefaultSuffixMin, &source);
            if (cnt && in_subset[i] && (cnt >= 6 || (cnt >= 4 && s.ema_accept < float(cnt)))) {
                if (arm.norepeat) {
                    if (std::find(s.used_sources.begin(), s.used_sources.end(), source) !=
                        s.used_sources.end()) cnt = 0;
                    else s.used_sources.push_back(source);
                }
                if (cnt) {
                    s.suffix_hit = true;
                    const uint32_t cap = s.draft_cap(active, true, arm.max_active, arm.multi_k);
                    s.pending_draft_count = std::min({cnt, remaining, cap});
                    if (!s.pending_draft_count) s.suffix_hit = false;
                    else { s.pending_q_deterministic = true; src[i] = SRC_SUFFIX; }
                }
            }
            if (!s.suffix_hit && arm.learned && in_subset[i]) {
                const uint32_t k = std::min({remaining,
                        s.draft_cap(active, true, arm.max_active, arm.multi_k),
                        uint32_t(kMaxDraftBlock)});
                if (k) {
                    // Build the frozen proposal chain from the committed prefix only.
                    uint32_t tail[4] = {0, 0, 0, 0};
                    for (int b = 0; b < 4; ++b)
                        tail[b] = s.hist.at(s.hist.end >= uint32_t(4 - b) ? s.hist.end - 4 + b : 0);
                    for (uint32_t j = 0; j < k; ++j) {
                        uint32_t qid[4]; double qw[4];
                        drafter_q(sessions[i], key4(tail[0], tail[1], tail[2], tail[3]), qid, qw,
                                   pos + j < sessions[i].gt.size() ? sessions[i].gt[pos + j] : UINT32_MAX);
                        uint32_t pick = qid[0];
                        if (arm.best2) {
                            const uint64_t h = mix64(base_seed ^ step_id ^
                                                     (uint64_t(s.seq_id) << 32) ^ j ^ 0xBEEFULL);
                            pick = (h & 1u) ? qid[1] : qid[0];
                        } else {
                            const uint64_t h = mix64(base_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                                                     (uint64_t(s.seq_id) << 32) ^ j);
                            const double u = double(h >> 11) * 0x1p-53;
                            double acc = 0.0; pick = qid[3];
                            for (int c = 0; c < 4; ++c) { acc += qw[c]; if (u < acc) { pick = qid[c]; break; } }
                        }
                        s.pending_drafts[j] = pick;
                        tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3]; tail[3] = pick;
                    }
                    s.pending_draft_count = k;
                    src[i] = SRC_LEARNED;
                }
            }
            if (src[i] == SRC_NONE) { ++elig[0]; continue; }
            ++elig[src[i]];
            quotas[i].limit = s.pending_draft_count;
            quotas[i].weight = s.suffix_hit ? float(s.pending_draft_count)
                                            : std::max(1.f, s.ema_accept);
        }
        allocate_drafts(quotas, kSpecBatchRows - std::max(active, unsigned(n)));

        uint32_t step_rows = 0, step_draft_rows = 0;
        for (size_t i = 0; i < n; ++i) {
            Seq &s = seqs[i];
            const uint32_t pos = sessions[i].prefix_len + m.committed[i];
            if (pos >= sessions[i].gt.size()) continue;
            const VerifyPlan vp = spec_verify_plan(quotas[i].granted, s.emitted, 0u);
            const uint32_t rows = vp.rows;
            step_rows += rows;
            if (src[i] == SRC_LEARNED) step_draft_rows += vp.drafts;
            m.offered += quotas[i].granted; m.realized += vp.drafts;
            m.src_count[src[i]]++;

            uint32_t emitted_now = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t ppos = pos + r;
                if (ppos >= sessions[i].gt.size()) break;
                uint32_t pid[4]; double pw[4];
                target_p(sessions[i], ppos, pid, pw);
                uint32_t token;
                if (!sampled) {
                    token = pid[0];                              // greedy argmax
                } else {
                    // forward.cpp:554 — sample RNG keyed on step_id, not position only
                    const uint64_t sd = mix64(base_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                                              (uint64_t(s.seq_id) << 32) ^ (s.emitted + r));
                    const double u = double(sd >> 11) * 0x1p-53;
                    token = pid[0];
                    if (u >= 0.85) token = pid[1 + uint32_t((u - 0.85) / 0.05) % 3u];
                }
                bool accept = false;
                if (r + 1 < rows && r < quotas[i].granted) {
                    const uint32_t d = s.pending_drafts[r];
                    if (!sampled || src[i] == SRC_SUFFIX) {
                        accept = (d == token);          // Greedy, or OneHot for deterministic Q
                    } else {
                        // Lossless rule, forward.cpp:3153-3157: accept w.p. min(1, P/Q)
                        uint32_t qid[4]; double qw[4];
                        const uint32_t base = s.hist.end >= 4 ? s.hist.end - 4 : 0;
                        uint32_t tail[4];
                        for (int b = 0; b < 4; ++b)
                            tail[b] = (base + uint32_t(b) < s.hist.end) ? s.hist.at(base + uint32_t(b)) : 0;
                        for (uint32_t j = 0; j < r; ++j) {
                            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
                            tail[3] = s.pending_drafts[j];
                        }
                        drafter_q(sessions[i], key4(tail[0], tail[1], tail[2], tail[3]), qid, qw,
                                   ppos < sessions[i].gt.size() ? sessions[i].gt[ppos] : UINT32_MAX);
                        const double qd = mass_of(qid, qw, d), pd = mass_of(pid, pw, d);
                        if (qd > 0.0) {
                            const uint64_t vs = mix64(base_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                                                      (uint64_t(s.seq_id) << 32) ^ (s.emitted + r) ^
                                                      0xD1B54A32D192ED03ULL);
                            const double u2 = double(vs >> 11) * 0x1p-53;
                            if (u2 * qd < pd) { accept = true; token = d; }
                        }
                    }
                }
                ++emitted_now;
                streams[i].push_back(token);
                s.hist.append(token);
                if (accept) { ++m.accepted; continue; }
                if (r + 1 < rows) { ++m.rejected; m.discarded += (rows - r - 1); }
                break;                                     // correction token ends the run
            }
            if (emitted_now) {
                m.committed[i] += emitted_now; s.emitted += emitted_now;
                s.processed += emitted_now; m.commits += emitted_now;
                s.observe(rows, emitted_now);
                for (uint32_t j = 0; j < emitted_now; ++j) m.deliver_t[i].push_back(m.time_s);
            }
        }
        m.rows += step_rows; m.draft_rows += step_draft_rows;
        m.rows_per_step_sum += step_rows;
        m.rows_per_step_max = std::max(m.rows_per_step_max, step_rows);
        ++m.steps;
        cursor = (cursor + 1) % n;
        const uint64_t q_bytes = uint64_t(step_draft_rows) * kVocab * 8ull;
        m.q_bytes_peak = std::max(m.q_bytes_peak, q_bytes);
        m.time_s += cost.t_fixed + cost.t_row * step_rows + cost.t_draft_row * step_draft_rows +
                    cost.t_q_byte * double(q_bytes);
        if (m.steps > 400000) break;
        bool done = true;
        for (size_t i = 0; i < n; ++i) if (m.committed[i] < gen_tokens) done = false;
        if (done) break;
    }
    for (size_t i = 0; i < n; ++i) m.stream_hash[i] = hash_stream(streams[i]);
    m.gt_mismatch = 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < streams[i].size(); ++j) {
            const uint32_t expect = sessions[i].gt[sessions[i].prefix_len + j];
            if (streams[i][j] != expect) ++m.gt_mismatch;
        }
    uint64_t resident = 0;
    for (size_t i = 0; i < n; ++i)
        resident += 3ull * kHistoryCap * 4ull + uint64_t(kSpecCompMaxRows) * 4ull;
    m.resident_bytes = resident + m.q_bytes_peak;
    return m;
}

struct Roll { double min_tokens = 0, p99_gap = 0, max_stall = 0; };
static Roll rolling(const Metrics &m) {
    Roll r; r.min_tokens = 1e18;
    for (size_t i = 0; i < m.deliver_t.size(); ++i) {
        const auto &t = m.deliver_t[i];
        if (t.empty()) { r.min_tokens = 0; continue; }
        for (double start = 0.0; start + 10.0 <= m.time_s; start += 1.0) {
            size_t c = 0;
            for (double x : t) if (x >= start && x < start + 10.0) ++c;
            r.min_tokens = std::min(r.min_tokens, double(c));
        }
        std::vector<double> gaps;
        for (size_t j = 1; j < t.size(); ++j) gaps.push_back(t[j] - t[j - 1]);
        if (!gaps.empty()) {
            std::sort(gaps.begin(), gaps.end());
            r.p99_gap = std::max(r.p99_gap, gaps[size_t(double(gaps.size()) * 0.99)]);
            r.max_stall = std::max(r.max_stall, gaps.back());
        }
        r.max_stall = std::max(r.max_stall, t.front());
    }
    if (r.min_tokens > 1e17) r.min_tokens = 0;
    return r;
}

int main(int argc, char **argv) {
    const uint32_t n_sessions = 8, gen_tokens = 400, prefix_len = 200;
    const uint64_t row_budget = (argc > 1) ? strtoull(argv[1], nullptr, 10) : 3200ull;
    const bool sampled = (argc > 2) && std::string(argv[2]) == "sampled";
    const double rho = (argc > 3) ? atof(argv[3]) : 0.02;
    g_oracle = (argc > 4) ? atof(argv[4]) : 0.0;

    std::vector<Session> sessions(n_sessions);
    const Kind kinds[8] = {CODE_NOVEL, CODE_NOVEL, EDIT, EDIT, PROSE, PROSE, REASONING, REASONING};
    for (uint32_t i = 0; i < n_sessions; ++i) {
        Session &s = sessions[i];
        s.kind = kinds[i]; s.id = i; s.seed = mix64(0x5EED0000ULL + i);
        s.prefix_len = prefix_len;
        s.motif.resize(12);
        for (uint32_t j = 0; j < 12; ++j) s.motif[j] = uint32_t(mix64(s.seed + j * 977u) % kVocab);
        for (uint32_t j = 0; j < 12; ++j) {
            const uint32_t a = s.motif[j], b = s.motif[(j + 1) % 12];
            const uint32_t c = s.motif[(j + 2) % 12], d = s.motif[(j + 3) % 12];
            s.drafter[key4(a, b, c, d)] = s.motif[(j + 4) % 12];
        }
        s.gt.resize(prefix_len + gen_tokens + 64);
        for (uint32_t j = 0; j < s.gt.size(); ++j) s.gt[j] = gen_token(s, j);
    }

    Cost cost;
    cost.t_fixed = 1.0 / (1.0 + 8.0 * rho) * 0.11574;
    cost.t_row = cost.t_fixed * rho;
    cost.t_draft_row = cost.t_row * 0.35;
    cost.t_q_byte = cost.t_row / (1024.0 * 1024.0);

    const Arm arms[] = {
        {"ordinary",    false, 3, 2, false, false, false, false, 8},
        {"s8_default",  true,  3, 2, true,  false, false, false, 8},
        {"s8_multi3",   true,  8, 3, true,  false, false, false, 8},
        {"best2",       true,  8, 3, true,  true,  false, false, 8},
        {"rotate_m3",   true,  3, 2, false, false, true,  false, 3},
        {"norepeat_m3", true,  3, 2, false, false, true,  true,  3},
    };
    const size_t n_arms = sizeof(arms) / sizeof(arms[0]);

    std::printf("# MA16 row_budget=%llu sampled=%d rho=%.4f g_oracle=%.3f sessions=%u gen=%u\n",
                (unsigned long long)row_budget, int(sampled), rho, g_oracle, n_sessions, gen_tokens);
    std::printf("# cost: t_fixed=%.6f t_row=%.8f t_draft_row=%.8f t_q_byte=%.3e (L2 model)\n",
                cost.t_fixed, cost.t_row, cost.t_draft_row, cost.t_q_byte);
    std::printf("%-12s %7s %8s %8s %8s %8s %9s %8s %8s %8s %9s %8s\n", "arm", "steps",
                "rows", "draftrow", "commits", "tok/step", "time_s", "min10s", "p99gap",
                "maxstall", "residentMB", "rows/step");

    std::vector<Metrics> results(n_arms);
    std::vector<std::array<uint64_t, 3>> elig(n_arms);
    for (size_t a = 0; a < n_arms; ++a) {
        std::array<uint64_t, 3> e{0, 0, 0};
        results[a] = run_arm(arms[a], sessions, gen_tokens, sampled, row_budget, cost,
                             0x1234ULL, e.data());
        elig[a] = e;
        const Metrics &m = results[a];
        const Roll r = rolling(m);
        std::printf("%-12s %7llu %8llu %8llu %8llu %8.4f %9.3f %8.0f %8.4f %8.4f %9.1f %8.2f\n",
                    arms[a].name, (unsigned long long)m.steps, (unsigned long long)m.rows,
                    (unsigned long long)m.draft_rows, (unsigned long long)m.commits,
                    m.steps ? double(m.commits) / double(m.steps) : 0.0, m.time_s, r.min_tokens,
                    r.p99_gap, r.max_stall, double(m.resident_bytes) / 1048576.0,
                    m.steps ? m.rows_per_step_sum / double(m.steps) : 0.0);
    }

    std::printf("\n# eligibility by source, counted per session-step: none / learned / suffix\n");
    for (size_t a = 0; a < n_arms; ++a)
        std::printf("%-12s %9llu %9llu %9llu\n", arms[a].name, (unsigned long long)elig[a][0],
                    (unsigned long long)elig[a][1], (unsigned long long)elig[a][2]);

    std::printf("\n# proposal accounting: offered realized accepted rejected discarded\n");
    for (size_t a = 0; a < n_arms; ++a)
        std::printf("%-12s %8llu %8llu %8llu %8llu %8llu\n", arms[a].name,
                    (unsigned long long)results[a].offered, (unsigned long long)results[a].realized,
                    (unsigned long long)results[a].accepted, (unsigned long long)results[a].rejected,
                    (unsigned long long)results[a].discarded);

    std::printf("\n# losslessness: committed stream hash per session\n");
    for (size_t a = 0; a < n_arms; ++a) {
        std::printf("%-12s", arms[a].name);
        for (uint32_t i = 0; i < n_sessions; ++i)
            std::printf(" %016llx", (unsigned long long)results[a].stream_hash[i]);
        std::printf("\n");
    }
    uint64_t total_mismatch = 0;
    for (size_t a = 0; a < n_arms; ++a) total_mismatch += results[a].gt_mismatch;
    std::printf("\nCOMMITTED_TOKENS_DIFFERING_FROM_TARGET=%llu sampled=%d\n",
                (unsigned long long)total_mismatch, int(sampled));

    std::printf("\n# no-withholding invariant (every session commits in every arm)\n");
    for (size_t a = 0; a < n_arms; ++a) {
        const auto &c = results[a].committed;
        std::printf("%-12s min=%u max=%u\n", arms[a].name,
                    *std::min_element(c.begin(), c.end()), *std::max_element(c.begin(), c.end()));
    }
    return 0;
}
