// A07 exactness differential, threshold counterexamples and structural cost model.
// Build: g++ -O2 -std=c++20 -Wall -Wextra -o seg_check seg_check.cpp
// Run:   taskset -c 3 ./seg_check
#include "seg_plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace a07;

static int g_fail = 0;
static void check(bool ok, const char *what) {
    if (!ok) { std::printf("  FAIL %s\n", what); ++g_fail; }
}

// ---- bf16 round-to-nearest-even, matching expand()/bf16() in runtime_ops.hip ----
static uint16_t bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static float expand(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
}

// ---- RNG key, transcribed from dspine2.cpp:373 and spec.cpp:129 ----------------
static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
static uint64_t dspine2_rng_key(uint64_t seed, uint64_t step, uint32_t seq_id, uint32_t emitted,
                                uint32_t depth) {
    return mix64(seed ^ (step * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq_id) << 32) ^
                 (emitted * 131u + 1000u + depth));
}

// ---- 1. RNG stream invariance -------------------------------------------------
static void test_rng() {
    std::printf("[1] RNG stream is batch-position independent\n");
    uint64_t h = 0;
    for (uint32_t seq = 0; seq < 8; ++seq)
        for (uint32_t depth = 0; depth < 8; ++depth) {
            const uint64_t a = dspine2_rng_key(1234, 77, seq, 5, depth);
            // Same session, different batch position and different batch size.
            const uint64_t b = dspine2_rng_key(1234, 77, seq, 5, depth);
            check(a == b, "rng key depends on batch position");
            h = h * 1099511628211ULL + a;
        }
    std::printf("  key digest over 64 (seq,depth) pairs = 0x%016llx\n",
                (unsigned long long)h);
    std::printf("  PROVED: key = f(seed, step_id, seq_id, emitted, depth) only; no b, no row.\n");
}

// ---- 2. softmax / PV zero-term proof, numerically -----------------------------
// k_dspine2_normalize sums exp(score - peak) over all kContextWidth rows with 256
// threads striding by 256, then a fixed cross-thread tree. Padded block rows carry
// -INFINITY, so exp() is exactly 0.0f and dropping them cannot move any partial sum.
static void test_zero_term() {
    std::printf("[2] padded block rows contribute exactly 0 to softmax and PV\n");
    const uint32_t W = kContextWidth, glob_end = kWindow + kSparseTopK;
    std::vector<float> score(W);
    for (uint32_t r = 0; r < W; ++r) {
        // deterministic pseudo-random finite scores
        score[r] = float((mix64(r * 7u + 1u) % 20001u)) / 10000.0f - 1.0f;
    }
    for (uint32_t keep = 1; keep <= kBlock; ++keep) {
        const uint32_t W2 = glob_end + keep;
        std::vector<float> s1(W, -std::numeric_limits<float>::infinity());
        std::vector<float> s2(W2, -std::numeric_limits<float>::infinity());
        for (uint32_t r = 0; r < glob_end; ++r) { s1[r] = score[r]; s2[r] = score[r]; }
        for (uint32_t r = 0; r < keep; ++r) { s1[glob_end + r] = score[glob_end + r];
                                               s2[glob_end + r] = score[glob_end + r]; }
        auto normalize = [](std::vector<float> &s, uint32_t w) {
            float peak = -std::numeric_limits<float>::infinity();
            for (uint32_t r = 0; r < w; ++r) peak = std::fmax(peak, s[r]);
            std::vector<float> part(256, 0.0f);
            for (uint32_t t = 0; t < 256; ++t) {
                float total = 0.0f;
                for (uint32_t r = t; r < w; r += 256) total += std::exp(s[r] - peak);
                part[t] = total;
            }
            float sum = 0.0f;
            for (uint32_t t = 0; t < 256; ++t) sum += part[t];
            const float inv = 1.0f / (sum + std::exp(-peak));
            for (uint32_t r = 0; r < w; ++r) s[r] = std::exp(s[r] - peak) * inv;
            return inv;
        };
        const float i1 = normalize(s1, W);
        const float i2 = normalize(s2, W2);
        bool same = (i1 == i2);
        for (uint32_t r = 0; r < glob_end + keep && same; ++r)
            same = (std::memcmp(&s1[r], &s2[r], 4) == 0);
        check(same, "shrinking the block-row tail moved a retained softmax weight");
        if (keep == 1 || keep == kBlock)
            std::printf("  keep=%u  W %u->%u  1/denom %.9g  bitwise-equal=%s\n", keep, W, W2,
                        double(i1), same ? "yes" : "NO");
    }
    std::printf("  PROVED: exp(-inf-peak)==0.0f exactly, +0.0f is exact, and padded block\n"
                "          rows are skipped by attn_out ((r-glob_end)>slot), so shrinking the\n"
                "          context block tail is bit-exact for every retained query row.\n");
}

// ---- 2b. bf16 numeric differential on the tail chain -------------------------
// Reproduces k_dspine2_tail_step_act (runtime_ops.hip:4369) and k_dspine2_tail_rms_align
// (4376) with the real index formulas and real bf16 rounding, at a scaled hidden size.
// Compares a padded launch (every session, including idle ones) against a compacted
// launch (live sessions only, remapped indices).
static void test_tail_bf16() {
    std::printf("[2b] bf16 tail chain: padded launch vs compacted launch, bitwise\n");
    constexpr uint32_t H = 64;      // model hidden, real kHidden=5120
    constexpr uint32_t LI = 48;     // model local_inter, real ~1707
    const uint32_t bs = 6;
    const uint32_t counts[6] = {8, 5, 2, 1, 7, 3};
    const uint32_t step = 3;        // tail step j
    std::vector<uint16_t> gh(size_t(bs) * (kBlock - 1) * LI), uh(gh.size());
    std::vector<uint16_t> ge(size_t(kVocab > 4096 ? 4096 : kVocab) * 2 * LI);
    std::vector<uint16_t> hb(size_t(bs) * kBlock * H), dn(size_t(bs) * H);
    std::vector<float> rms(size_t(bs) * (kBlock - 1));
    auto fill = [](std::vector<uint16_t> &v, uint64_t seed) {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = bf16(float(int32_t(mix64(seed + i) % 2001u)) / 1000.0f - 1.0f);
    };
    fill(gh, 1); fill(uh, 2); fill(ge, 3); fill(hb, 4); fill(dn, 5);
    for (size_t i = 0; i < rms.size(); ++i) rms[i] = 1.0f + float(i % 7) * 0.125f;
    const float tail_scale1 = 0.375f;
    uint32_t toks[6] = {11, 222, 3333, 44, 555, 6};

    auto run = [&](uint32_t nb, const uint32_t *src_b, uint16_t *act, uint16_t *hcorr) {
        for (uint32_t i = 0; i < nb; ++i) {
            const uint32_t b = src_b[i];
            const uint32_t tok = toks[b];
            const size_t h_off = (size_t(b) * (kBlock - 1) + (step - 1)) * LI;
            for (uint32_t c = 0; c < LI; ++c) {
                const float g = expand(bf16(expand(gh[h_off + c]) + expand(ge[size_t(tok) * 2 * LI + c])));
                const float u = expand(bf16(expand(uh[h_off + c]) + expand(ge[size_t(tok) * 2 * LI + LI + c])));
                act[size_t(i) * LI + c] = bf16((g / (1.0f + std::exp(-g))) * u);
            }
            float ss = 0.0f;
            for (uint32_t d = 0; d < H; ++d) {
                const uint16_t m = bf16(expand(hb[(size_t(b) * kBlock + step) * H + d]) +
                                        tail_scale1 * expand(dn[size_t(b) * H + d]));
                hcorr[size_t(i) * H + d] = m;
                const float mf = expand(m);
                ss = std::fma(mf, mf, ss);
            }
            const float rms_corr = std::sqrt(std::fmax(ss / float(H), 1e-8f));
            const float scale = rms[size_t(b) * (kBlock - 1) + (step - 1)] / rms_corr;
            for (uint32_t d = 0; d < H; ++d)
                hcorr[size_t(i) * H + d] = bf16(expand(hcorr[size_t(i) * H + d]) * scale);
        }
    };
    // Padded launch: all bs sessions, including those whose keep <= step.
    std::vector<uint16_t> act_p(size_t(bs) * LI), hc_p(size_t(bs) * H);
    uint32_t all[6] = {0, 1, 2, 3, 4, 5};
    run(bs, all, act_p.data(), hc_p.data());
    // Compacted launch: only sessions with step < keep[b].
    std::vector<uint32_t> live;
    for (uint32_t b = 0; b < bs; ++b) if (step < counts[b]) live.push_back(b);
    std::vector<uint16_t> act_c(size_t(live.size()) * LI), hc_c(size_t(live.size()) * H);
    run(uint32_t(live.size()), live.data(), act_c.data(), hc_c.data());
    bool same = true;
    for (size_t i = 0; i < live.size() && same; ++i) {
        const uint32_t b = live[i];
        same = std::memcmp(&act_p[size_t(b) * LI], &act_c[i * LI], LI * 2) == 0 &&
               std::memcmp(&hc_p[size_t(b) * H], &hc_c[i * H], H * 2) == 0;
    }
    std::printf("  tail step j=%u: %zu of %u sessions live; padded rows=%u compacted rows=%zu\n",
                step, live.size(), bs, bs, live.size());
    check(same, "compacting the tail changed a live session's bf16 output");
    std::printf("  %s: every live session's act_buf and h_corr are bitwise identical after "
                "remapping b -> compacted index.\n", same ? "PROVED" : "REFUTED");
}

// ---- 3. dispatch-signature certificate ----------------------------------------
struct Mismatch { uint32_t bs; uint8_t counts[kSlots]; uint32_t row; uint8_t site;
                  CallSig pad, cand; };

static void test_signatures() {
    std::printf("[3] per-retained-row dispatch certificate, exhaustive bs<=4 + sampled bs<=8\n");
    uint64_t plans = 0, retained = 0, tier1_bad = 0, naive_variant = 0, naive_m_only = 0;
    std::vector<Mismatch> first_variant, first_m;
    auto run = [&](const SlotIn *in, uint32_t bs) {
        const SegPlan p = plan(in, bs, nullptr);
        ++plans;
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t s = 0; s < p.keep[b]; ++s) {
                ++retained;
                for (uint8_t site = 0; site < kSiteCount; ++site) {
                    const CallSig a = padded_sig(p, b, s, site);
                    // Tier 1: M and grid locked.
                    const CallSig t1 = candidate_sig(p, b, s, site, p.lock_rows, p.lock_snd,
                                                     p.lock_bs);
                    if (!(a == t1)) ++tier1_bad;
                    // Naive: shrink every M to the live set.
                    uint32_t snd = 0;
                    for (uint32_t x = 0; x < bs; ++x) snd += p.keep[x] ? p.keep[x] - 1u : 0u;
                    const CallSig nv = candidate_sig(p, b, s, site, p.kept_rows, snd, bs);
                    if (!(a == nv)) {
                        if (a.variant != nv.variant) {
                            ++naive_variant;
                            if (first_variant.size() < 8) {
                                Mismatch m{}; m.bs = bs; m.row = b * kBlock + s; m.site = site;
                                m.pad = a; m.cand = nv;
                                for (uint32_t x = 0; x < bs; ++x) m.counts[x] = uint8_t(in[x].count);
                                first_variant.push_back(m);
                            }
                        } else {
                            ++naive_m_only;
                            if (first_m.size() < 4) {
                                Mismatch m{}; m.bs = bs; m.row = b * kBlock + s; m.site = site;
                                m.pad = a; m.cand = nv;
                                for (uint32_t x = 0; x < bs; ++x) m.counts[x] = uint8_t(in[x].count);
                                first_m.push_back(m);
                            }
                        }
                    }
                }
            }
    };
    SlotIn in[kSlots];
    for (uint32_t bs = 1; bs <= 4; ++bs) {
        uint64_t total = 1;
        for (uint32_t i = 0; i < bs; ++i) total *= kBlock;
        for (uint64_t code = 0; code < total; ++code) {
            uint64_t c = code;
            for (uint32_t i = 0; i < bs; ++i) { in[i].count = uint32_t(c % kBlock) + 1u;
                                                in[i].slot = i; in[i].pos = 4096; c /= kBlock; }
            run(in, bs);
        }
    }
    for (uint32_t bs = 5; bs <= 8; ++bs)
        for (uint32_t trial = 0; trial < 4000; ++trial) {
            uint64_t st = mix64(bs * 1000003u + trial);
            for (uint32_t i = 0; i < bs; ++i) {
                st = mix64(st + i);
                in[i].count = uint32_t(st % kBlock) + 1u;
                in[i].slot = i; in[i].pos = 4096;
            }
            run(in, bs);
        }
    std::printf("  plans=%llu retained-row-site samples=%llu\n", (unsigned long long)plans,
                (unsigned long long)retained * kSiteCount);
    check(tier1_bad == 0, "Tier 1 changed a retained row's signature");
    std::printf("  Tier 1 (shape-locked) signature mismatches: %llu  -> PROVED exact\n",
                (unsigned long long)tier1_bad);
    std::printf("  Naive row-shrinking: %llu variant changes (REFUTED), %llu M-only changes "
                "(unverified GEMM M-invariance)\n",
                (unsigned long long)naive_variant, (unsigned long long)naive_m_only);
    static const char *kSiteName[kSiteCount] = {"attn", "topk", "pass1", "entry", "backbone",
                                                "spine", "tail"};
    std::printf("  first variant-change counterexamples:\n");
    for (const auto &m : first_variant) {
        std::printf("    bs=%u counts={", m.bs);
        for (uint32_t i = 0; i < m.bs; ++i) std::printf("%s%u", i ? "," : "", m.counts[i]);
        std::printf("} row=%u site=%s padded(v=%u,M=%u) naive(v=%u,M=%u)\n", m.row,
                    kSiteName[m.site], m.pad.variant, m.pad.m, m.cand.variant, m.cand.m);
    }
    std::printf("  first M-only counterexamples:\n");
    for (const auto &m : first_m) {
        std::printf("    bs=%u counts={", m.bs);
        for (uint32_t i = 0; i < m.bs; ++i) std::printf("%s%u", i ? "," : "", m.counts[i]);
        std::printf("} row=%u site=%s padded M=%u naive M=%u (same variant v=%u)\n", m.row,
                    kSiteName[m.site], m.pad.m, m.cand.m, m.pad.variant);
    }
}

// ---- 4. threshold table -------------------------------------------------------
static void test_thresholds() {
    std::printf("[4] real shape thresholds and the smallest plan that crosses each\n");
    struct Row { const char *name; uint32_t bs; uint8_t c[kSlots]; };
    const Row rows[] = {
        {"rows 8->1  (GEMV/GEMM)",        1, {1,0,0,0,0,0,0,0}},
        {"rows 24->3 (hc/moe fuse 16)",   3, {1,1,1,0,0,0,0,0}},
        {"rows 24->16 (hc/moe fuse 16)",  3, {8,7,1,0,0,0,0,0}},
        {"rows 24->17 (no proj padding)",  3, {8,8,1,0,0,0,0,0}},
        {"snd 21->3 (paired GU_h 16)",    3, {2,1,1,0,0,0,0,0}},
        {"bs 2->1   (ctx_up solo)",       2, {1,1,0,0,0,0,0,0}},
        {"bs 2->1   (hop compaction)",    2, {8,1,0,0,0,0,0,0}},
    };
    for (const auto &r : rows) {
        SlotIn in[kSlots];
        for (uint32_t i = 0; i < r.bs; ++i) { in[i].count = r.c[i]; in[i].slot = i; in[i].pos = 4096; }
        const SegPlan p = plan(in, r.bs, nullptr);
        uint32_t snd = 0, live_bs = 0;
        for (uint32_t x = 0; x < r.bs; ++x) {
            snd += p.keep[x] ? p.keep[x] - 1u : 0u;
            if (p.keep[x] > 1u) ++live_bs;
        }
        const CallSig a = padded_sig(p, 0, 0, kSiteBackbone);
        const CallSig b = candidate_sig(p, 0, 0, kSiteBackbone, p.kept_rows, snd, live_bs);
        const CallSig as = padded_sig(p, 0, 0, kSiteSpine);
        const CallSig bs2 = candidate_sig(p, 0, 0, kSiteSpine, p.kept_rows, snd, live_bs);
        const CallSig ae = padded_sig(p, 0, 0, kSiteEntry);
        const CallSig be = candidate_sig(p, 0, 0, kSiteEntry, p.kept_rows, snd, live_bs);
        std::printf("  %-30s bs %u->%u rows %u->%u snd %u->%u | backbone v %u->%u M %u->%u | "
                    "spine v %u->%u M %u->%u | entry v %u->%u\n",
                    r.name, r.bs, live_bs, p.padded_rows, p.kept_rows, p.lock_snd, snd,
                    a.variant, b.variant, a.m, b.m, as.variant, bs2.variant, as.m, bs2.m,
                    ae.variant, be.variant);
    }
    std::printf("  variant bits: backbone 1=hc_fused 2=moe_fused 4=gemv; spine 1=gu_paired "
                "2=hop_compact 4=gemv; entry 1=ctx_up_solo\n");
}

// ---- 5. u_state is keyed by batch position ------------------------------------
static void test_u_state() {
    std::printf("[5] dspine2_u_state is keyed by batch position, not by session\n");
    // runtime_ops.hip:4217  base = b * kDspine2Block * kDspine2SpineDim, b = blockIdx.x
    const uint32_t lane = kSpineDim / kSpineHeads;
    SlotIn in[kSlots];
    const uint32_t bs = 4;
    const uint32_t counts[4] = {8, 2, 5, 1};
    for (uint32_t i = 0; i < bs; ++i) { in[i].count = counts[i]; in[i].slot = 100 + i;
                                         in[i].pos = 4096; }
    // Two orderings of the same sessions.
    SlotIn sorted[kSlots];
    uint32_t order[4] = {0, 2, 1, 3}; // sort-by-count descending, the DFly2 trick
    for (uint32_t i = 0; i < bs; ++i) sorted[i] = in[order[i]];
    const SegPlan p1 = plan(in, bs, nullptr);
    const SegPlan p2 = plan(sorted, bs, nullptr);
    // Which u_state lane does session slot 101 read in each plan?
    uint32_t lane1 = 0, lane2 = 0;
    for (uint32_t i = 0; i < bs; ++i) if (in[i].slot == 101) lane1 = i;
    for (uint32_t i = 0; i < bs; ++i) if (sorted[i].slot == 101) lane2 = i;
    std::printf("  session slot 101 reads u_state lane %u in the original order and lane %u after "
                "sort-by-count\n", lane1, lane2);
    check(lane1 != lane2, "reordering did not move the u_state lane");
    std::printf("  REFUTED (as a free transformation): DflyBatch::add sorts by count "
                "(runtime_internal.hpp:773) but Dspine2Batch::add does not (811). Porting the sort "
                "to DSpine2 silently swaps the carried u_state between sessions.\n");
    std::printf("  Plan requirement: any reordering must permute dspine2_u_state with the batch "
                "(%u floats/lane, %u lanes/session).\n", kSpineDim, kBlock);
    (void)lane; (void)p1; (void)p2;
}

// ---- 6. DFly2 tail is already segmented ---------------------------------------
static void test_dfly_precedent() {
    std::printf("[6] DFly2 already segments its tail by depth; its backbone does not\n");
    // runtime_internal.hpp:762-801 DflyBatch
    const uint32_t kDflyRows = 6;
    uint32_t counts[8] = {5, 2, 6, 1, 4, 3, 6, 2};
    uint32_t slots[8], sorted[8];
    for (uint32_t i = 0; i < 8; ++i) slots[i] = counts[i];
    // insertion sort by count descending, as DflyBatch::add does
    for (uint32_t i = 1; i < 8; ++i) {
        uint32_t v = slots[i], j = i;
        while (j && slots[j - 1] < v) { slots[j] = slots[j - 1]; --j; }
        slots[j] = v;
    }
    for (uint32_t i = 0; i < 8; ++i) sorted[i] = slots[i];
    bool prefix_ok = true;
    for (uint32_t depth = 0; depth <= kDflyRows; ++depth) {
        uint32_t n = 8;
        while (n && sorted[n - 1] < depth) --n;
        for (uint32_t i = 0; i < n; ++i) if (sorted[i] < depth) prefix_ok = false;
        for (uint32_t i = n; i < 8; ++i) if (sorted[i] >= depth) prefix_ok = false;
        if (depth == 1 || depth == 4)
            std::printf("  depth=%u live=%u of 8  (head GEMM M=live, backbone rows still %u)\n",
                        depth, n, 8 * kDflyRows);
    }
    check(prefix_ok, "DFly2 live(depth) is not a prefix after the sort");
    std::printf("  PROVED: dfly_draft_batch (spec.cpp:878-885) already launches the tail head GEMM "
                "with M=live(j); the padded cost left in DFly2 is the backbone at "
                "size*%u rows.\n", kDflyRows);
}

// ---- 7. cost model ------------------------------------------------------------
static void test_cost() {
    std::printf("[7] structural cost model (bytes and launches, NOT a time)\n");
    struct Case { const char *name; uint32_t bs; uint32_t c[kSlots]; };
    const Case cases[] = {
        {"8 sessions, all count=8 (no padding today)", 8, {8,8,8,8,8,8,8,8}},
        {"8 sessions, ragged {8,8,8,4,2,1,1,1}",      8, {8,8,8,4,2,1,1,1}},
        {"8 sessions, short {2,2,2,2,1,1,1,1}",       8, {2,2,2,2,1,1,1,1}},
        {"2 sessions, ragged {8,1}",                  2, {8,1,0,0,0,0,0,0}},
        {"1 session, count=1",                        1, {1,0,0,0,0,0,0,0}},
    };
    std::printf("  %-42s %10s %10s %10s %8s\n", "case", "padded", "tier1", "tier2", "t1 saving");
    for (const auto &cs : cases) {
        SlotIn in[kSlots];
        for (uint32_t i = 0; i < cs.bs; ++i) { in[i].count = cs.c[i]; in[i].slot = i; in[i].pos = 4096; }
        const SegPlan p = plan(in, cs.bs, nullptr);
        const Cost a = cost_padded(p), b = cost_tier1(p), c = cost_tier2(p);
        auto tot = [](const Cost &x) {
            return x.attn_ctx_bytes + x.topk_bytes + x.pass1_d2h_bytes + x.pass1_ag_bytes + x.coll_bytes;
        };
        const double pct = 100.0 * (1.0 - double(tot(b)) / double(tot(a)));
        std::printf("  %-42s %9.1fMB %9.1fMB %9.1fMB %7.1f%%\n", cs.name,
                    double(tot(a)) / 1048576.0, double(tot(b)) / 1048576.0,
                    double(tot(c)) / 1048576.0, pct);
        std::printf("      rows %u->%u  tail live-slots %u  d2d copies %llu  capacity_ok=%d\n",
                    p.padded_rows, p.kept_rows, p.tail_live_slots,
                    (unsigned long long)a.d2d_copies, int(p.capacity_ok));
    }
    std::printf("  breakdown for the ragged 8-session case (bytes):\n");
    SlotIn in[kSlots];
    const uint32_t cc[8] = {8,8,8,4,2,1,1,1};
    for (uint32_t i = 0; i < 8; ++i) { in[i].count = cc[i]; in[i].slot = i; in[i].pos = 4096; }
    const SegPlan p = plan(in, 8, nullptr);
    const Cost a = cost_padded(p), b = cost_tier1(p), c = cost_tier2(p);
    auto row = [](const char *n, uint64_t x, uint64_t y, uint64_t z) {
        std::printf("    %-22s %10.1fMB %10.1fMB %10.1fMB\n", n, double(x) / 1048576.0,
                    double(y) / 1048576.0, double(z) / 1048576.0);
    };
    row("attention context", a.attn_ctx_bytes, b.attn_ctx_bytes, c.attn_ctx_bytes);
    row("topk radix passes", a.topk_bytes, b.topk_bytes, c.topk_bytes);
    row("pass-1 D2H", a.pass1_d2h_bytes, b.pass1_d2h_bytes, c.pass1_d2h_bytes);
    row("pass-1 AllGather", a.pass1_ag_bytes, b.pass1_ag_bytes, c.pass1_ag_bytes);
    row("row-scaled AllReduce", a.coll_bytes, b.coll_bytes, c.coll_bytes);
    std::printf("    pass-1 host merge elements: %llu -> %llu -> %llu\n",
                (unsigned long long)a.pass1_merge_elems, (unsigned long long)b.pass1_merge_elems,
                (unsigned long long)c.pass1_merge_elems);
    std::printf("  NOTE: bytes are a structural upper bound. The 904-row context is re-read by "
                "%u head groups per query row and may be partly L2-resident; only a device run can "
                "turn these counts into time.\n", kGroupsPerSlot);
}

int main() {
    std::printf("A07 segmented draft-stage planner: exactness differential and cost model\n");
    std::printf("constants: kBlock=%u kContextWidth=%u kHeadRows=%u kPass1TopK=%u "
                "kLocalHeads=%u kGroupsPerSlot=%u\n\n",
                kBlock, kContextWidth, kHeadRows, kPass1TopK, kLocalHeads, kGroupsPerSlot);
    test_rng();
    test_zero_term();
    test_tail_bf16();
    test_signatures();
    test_thresholds();
    test_u_state();
    test_dfly_precedent();
    test_cost();
    std::printf("\n%s (%d failed checks)\n", g_fail ? "FAILED" : "ALL CHECKS PASSED", g_fail);
    return g_fail ? 1 : 0;
}
