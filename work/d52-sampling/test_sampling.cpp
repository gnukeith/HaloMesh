#include "sampler_helpers.hpp"

#include <array>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace d52;

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            ++g_failures;                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                         \
    } while (0)

u32 fbits(float x) {
    u32 u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

u64 dbits(double x) {
    u64 u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float f32_next(float x, int dir) {
    return std::nextafterf(x, dir > 0 ? INFINITY : -INFINITY);
}

struct Layout {
    int sizes[3];
    u32 offsets[3];
};

Layout make_layout() {
    Layout l{};
    split32_extents(kVocab, l.sizes);
    l.offsets[0] = 0;
    l.offsets[1] = u32(l.sizes[0]);
    l.offsets[2] = u32(l.sizes[0] + l.sizes[1]);
    return l;
}

void fill_shard_rows(std::array<std::vector<float>, 3> &rows, const Layout &l,
                     const std::array<std::pair<u32, float>, 3> &active) {
    for (int r = 0; r < 3; ++r) rows[r].assign(size_t(l.sizes[r]), -1024.0f);
    for (const auto &[tok, logit] : active) {
        const int r = tok < l.offsets[1] ? 0 : (tok < l.offsets[2] ? 1 : 2);
        rows[r][tok - l.offsets[static_cast<size_t>(r)]] = logit;
    }
}

void combine_rank_stats(const std::array<StatsResult, 3> &st, ShardedSoftmaxGlobal &out) {
    float lm[3], ls[3];
    for (int r = 0; r < 3; ++r) {
        lm[r] = st[size_t(r)].local_max;
        ls[r] = st[size_t(r)].local_sum;
    }
    CHECK(combine_sharded_softmax_stats(lm, ls, out));
}

bool draft_owner_rank0(const SampleParams &sp, u64 step, u32 seq, u32 emitted, u32 depth,
                       const std::array<std::vector<float>, 3> &q_rows, const Layout &l,
                       float inv_t, const ShardedSoftmaxGlobal &qg, u32 expected_token) {
    Rng rng(draft_rng_seed_for(sp, step, seq, emitted, depth));
    const double u = rng.uniform01();
    int owner = -1;
    float local_target = 0.f;
    select_sharded_owner(qg.w, qg.local_sum, u, owner, local_target);
    if (owner != 0) return false;
    const SampleResult sr =
        sample_shard_fp32(q_rows[0].data(), u32(l.sizes[0]), l.offsets[0], inv_t, qg.local_max[0],
                          local_target);
    return sr.token == expected_token;
}

void test_layout_and_modes() {
    const Layout l = make_layout();
    std::printf("layout v=%d sizes={%d,%d,%d} offsets={%u,%u,%u} world=3\n", kVocab,
                l.sizes[0], l.sizes[1], l.sizes[2], l.offsets[0], l.offsets[1], l.offsets[2]);
    CHECK(l.sizes[0] + l.sizes[1] + l.sizes[2] == kVocab);
    CHECK(l.sizes[0] <= int(kSpecQMaxHeadRows));
    CHECK(l.sizes[1] <= int(kSpecQMaxHeadRows));
    CHECK(l.sizes[2] <= int(kSpecQMaxHeadRows));
    CHECK(l.sizes[0] % 32 == 0 && l.sizes[1] % 32 == 0 && l.sizes[2] % 32 == 0);
    for (u64 x = 1; x < 1000; ++x) {
        CHECK(splitmix_finalizer_inv(splitmix_finalizer(x)) == x);
        CHECK(mix64_inv(mix64(x)) == x);
    }

    SampleParams sp;
    sp.temperature = 1.0f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    CHECK(spec_unfiltered(sp));
    CHECK(!spec_greedy(sp));
    sp.top_p = 0.0f;
    CHECK(spec_unfiltered(sp));
    sp.top_p = 1.5f;
    CHECK(spec_unfiltered(sp));
    sp.top_p = 0.95f;
    CHECK(!spec_unfiltered(sp));
    sp.top_p = 1.0f;
    sp.top_k = 1;
    CHECK(!spec_unfiltered(sp));
    sp.top_k = 0;
    sp.temperature = 0.0f;
    CHECK(!spec_unfiltered(sp));
    CHECK(spec_greedy(sp));
    std::printf("modes: unfiltered(temp=1,top_k=0,top_p=1)=true; filtered/greedy skip sharded path\n");
}

void test_primary_residual_counterexample() {
    const Layout l = make_layout();
    const u32 tok[3] = {l.offsets[0], l.offsets[1], l.offsets[2]};
    const float logit_p0 = -0x1p-26f;
    const float logit_p1 = 0.0f;
    const float logit_p2 = -6.1875f;
    std::array<std::vector<float>, 3> p_rows, q_rows;
    fill_shard_rows(p_rows, l, {{{tok[0], logit_p0}, {tok[1], logit_p1}, {tok[2], logit_p2}}});
    fill_shard_rows(q_rows, l, {{{tok[0], 0.0f}, {tok[1], 0.0f}, {tok[2], -6.1875f}}});

    SampleParams sp;
    sp.temperature = 1.0f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    CHECK(spec_unfiltered(sp));
    const float inv_t = spec_inv_temp(sp.temperature);
    CHECK(inv_t == 1.0f);

    std::array<StatsResult, 3> pst{}, qst{};
    for (int r = 0; r < 3; ++r) {
        pst[size_t(r)] = verify_stats_fp32(p_rows[size_t(r)].data(), u32(l.sizes[r]), inv_t,
                                           tok[0], l.offsets[r]);
        qst[size_t(r)] =
            verify_stats_fp32(q_rows[size_t(r)].data(), u32(l.sizes[r]), inv_t, UINT32_MAX, 0);
    }
    ShardedSoftmaxGlobal pg{}, qg{};
    combine_rank_stats(pst, pg);
    combine_rank_stats(qst, qg);
    pg.draft_logit = pst[0].draft_logit;
    pg.has_draft = true;
    CHECK(pg.draft_logit == logit_p0);
    CHECK(pg.max_v == 0.0f);
    CHECK(qg.max_v == 0.0f);

    const float p_local0 = pst[0].local_max;
    const float p_local2 = pst[2].local_max;
    const float expf_p0 = expf(p_local0 * inv_t - pg.max_v);
    const float expf_q0 = expf(q_rows[0][0] * inv_t - qg.max_v);
    const float expf_p2 = expf(p_local2 * inv_t - pg.max_v);
    const float inv_z_p = float(1.0 / pg.sum_v);
    const float inv_z_q = float(1.0 / qg.sum_v);
    std::printf("caseA inv_z_p=%.17g(0x%08x) inv_z_q=%.17g(0x%08x) diff=%a\n", inv_z_p,
                fbits(inv_z_p), inv_z_q, fbits(inv_z_q), inv_z_p - inv_z_q);
    std::printf("caseA expf(p0)=%.9g(0x%08x) expf(q0)=%.9g(0x%08x) expf(p2)=%.9g(0x%08x)\n",
                expf_p0, fbits(expf_p0), expf_q0, fbits(expf_q0), expf_p2, fbits(expf_p2));
    CHECK(expf_p0 == 1.0f);
    CHECK(expf_q0 == 1.0f);
    CHECK(inv_z_p > inv_z_q);
    CHECK(fbits(inv_z_p) == fbits(inv_z_q) + 1u);

    const double p_d =
        std::exp(double(pg.draft_logit) * double(inv_t) - double(pg.max_v)) / pg.sum_v;
    const double q_d = std::exp(double(q_rows[0][0]) * double(inv_t) - double(qg.max_v)) /
                       qg.sum_v;
    std::printf("caseA p_d=%.17g q_d=%.17g p_d/q_d=%.17g reject_prob=%.17g\n", p_d, q_d,
                p_d / q_d, q_d - p_d);

    const u64 step_id = 1;
    const u32 seq_id = 1;
    const u32 emitted = 0;
    const u64 top53_max = (u64(1) << 53) - 1;
    SampleParams chosen{};
    u64 chosen_rng_seed = 0;
    double chosen_u_accept = 0.0, chosen_u_res = 0.0;
    bool found = false;
    for (u64 low = 0; low < 2048 && !found; ++low) {
        const u64 out1 = (top53_max << 11) | low;
        const u64 state1 = splitmix_finalizer_inv(out1);
        const u64 rng_seed = state1 - kGamma;
        if (!rng_seed) continue;
        Rng rng(rng_seed);
        const double u_accept = rng.uniform01();
        const double u_res = rng.uniform01();
        if (!(u_res > 0.01 && u_res < 0.49)) continue;
        if (!(u_accept * q_d >= p_d)) continue;
        SampleParams cand{};
        cand.seed = make_sp_seed_for_vrng(rng_seed, step_id, seq_id, emitted);
        if (vrng_seed_for(cand, step_id, seq_id, emitted) != rng_seed) continue;
        if (!draft_owner_rank0(cand, step_id, seq_id, emitted, 0, q_rows, l, inv_t, qg, tok[0]))
            continue;
        if (!draft_owner_rank0(cand, step_id, seq_id, emitted, 1, q_rows, l, inv_t, qg, tok[0]))
            continue;
        found = true;
        chosen = cand;
        chosen_rng_seed = rng_seed;
        chosen_u_accept = u_accept;
        chosen_u_res = u_res;
        std::printf("caseA seed witness: low11=%" PRIu64 " sp.seed=0x%016" PRIx64
                    " rng_seed=0x%016" PRIx64 " u_accept=%.17g u_res=%.17g\n",
                    low, u64(chosen.seed), chosen_rng_seed, u_accept, u_res);
        break;
    }
    CHECK(found);
    if (!found) return;

    Rng vrng(vrng_seed_for(chosen, step_id, seq_id, emitted));
    const double u_accept = vrng.uniform01();
    const double u_res = vrng.uniform01();
    CHECK(dbits(u_accept) == dbits(chosen_u_accept));
    CHECK(dbits(u_res) == dbits(chosen_u_res));
    CHECK(u_accept == 1.0 - 0x1p-53);
    CHECK(u_accept * q_d >= p_d);
    std::printf("caseA actual verify sequence: u_accept=%.17g rejects=1 u_res=%.17g\n", u_accept,
                u_res);

    ResidualRowParams base{};
    base.p_row = 0;
    base.q_row = 0;
    base.inv_t_p = spec_inv_temp(sp.temperature);
    base.max_p = pg.max_v;
    base.inv_z_p = float(1.0 / pg.sum_v);
    base.inv_t_q = spec_inv_temp(sp.temperature);
    base.max_q = qg.max_v;
    base.inv_z_q = float(1.0 / qg.sum_v);
    base.local_target = 0.f;
    base.pad = 0;

    float r_sums[3];
    for (int r = 0; r < 3; ++r)
        r_sums[r] =
            residual_sum_fp32(p_rows[size_t(r)].data(), q_rows[size_t(r)].data(),
                              u32(l.sizes[r]), base);
    std::printf("caseA FP32 residual sums: r0=%.17g r1=%.17g r2=%.17g total=%.17g\n", r_sums[0],
                r_sums[1], r_sums[2], double(r_sums[0]) + double(r_sums[1]) + double(r_sums[2]));
    CHECK(r_sums[0] == r_sums[1]);
    CHECK(r_sums[0] > 0.0f);
    CHECK(r_sums[2] == 0.0f);

    const float w_token0 = fmaxf(expf(p_rows[0][0] * inv_t - base.max_p) * base.inv_z_p -
                                     expf(q_rows[0][0] * inv_t - base.max_q) * base.inv_z_q,
                                 0.f);
    const float w_token2 = fmaxf(expf(p_rows[2][0] * inv_t - base.max_p) * base.inv_z_p -
                                     expf(q_rows[2][0] * inv_t - base.max_q) * base.inv_z_q,
                                 0.f);
    std::printf("caseA per-token FP32 weights: w0=%.17g(0x%08x) w2=%.17g(0x%08x)\n", w_token0,
                fbits(w_token0), w_token2, fbits(w_token2));
    CHECK(w_token0 > 0.0f);
    CHECK(w_token2 == 0.0f);

    const double rw[3] = {double(r_sums[0]), double(r_sums[1]), double(r_sums[2])};
    int owner = -1;
    float local_target = 0.f;
    select_sharded_owner(rw, r_sums, u_res, owner, local_target);
    CHECK(owner == 0);
    ResidualRowParams rp = base;
    rp.local_target = local_target;
    const SampleResult picked0 =
        sample_residual_fp32(p_rows[0].data(), q_rows[0].data(), u32(l.sizes[0]), l.offsets[0],
                             rp);
    std::printf("caseA residual sample owner=%d local_target=%.17g token=%u%s\n", owner,
                local_target, picked0.token,
                picked0.token == tok[0] ? " (rejected draft token 0)" : "");
    CHECK(picked0.token == tok[0]);

    bool any_rank2 = false;
    for (int i = 0; i < 1000; ++i) {
        int o = -1;
        float lt = 0.f;
        select_sharded_owner(rw, r_sums, double(i) / 1000.0, o, lt);
        if (o == 2) any_rank2 = true;
    }
    CHECK(!any_rank2);
    int owner_hi = -1;
    float lt_hi = 0.f;
    select_sharded_owner(rw, r_sums, 0.75, owner_hi, lt_hi);
    CHECK(owner_hi == 1);
    ResidualRowParams rp1 = base;
    rp1.local_target = lt_hi;
    const SampleResult picked1 =
        sample_residual_fp32(p_rows[1].data(), q_rows[1].data(), u32(l.sizes[1]), l.offsets[1],
                             rp1);
    CHECK(picked1.token == tok[1]);

    std::vector<float> full_p(size_t(kVocab), -1024.0f), full_q(size_t(kVocab), -1024.0f);
    full_p[tok[0]] = logit_p0;
    full_p[tok[1]] = logit_p1;
    full_p[tok[2]] = logit_p2;
    full_q[tok[0]] = 0.0f;
    full_q[tok[1]] = 0.0f;
    full_q[tok[2]] = -6.1875f;
    const auto p_ref = double_probs(full_p, 1.0f);
    const auto q_ref = double_probs(full_q, 1.0f);
    const auto r_ref = residual_probs(p_ref, q_ref);
    const double ref_z = sum_probs(r_ref);
    const double ref_r0 = r_ref[tok[0]], ref_r1 = r_ref[tok[1]], ref_r2 = r_ref[tok[2]];
    std::printf("caseA exact double residual: r0=%.17g r1=%.17g r2=%.17g z=%.17g\n", ref_r0,
                ref_r1, ref_r2, ref_z);
    std::printf("caseA exact residual conditional masses: t0=%.12g t1=%.12g t2=%.12g\n",
                ref_r0 / ref_z, ref_r1 / ref_z, ref_r2 / ref_z);
    CHECK(ref_r0 == 0.0);
    CHECK(ref_r1 > 0.0);
    CHECK(ref_r2 > 0.0);
    const double fp32_z = double(r_sums[0]) + double(r_sums[1]) + double(r_sums[2]);
    const double fp32_m0 = double(r_sums[0]) / fp32_z;
    const double fp32_m2 = double(r_sums[2]) / fp32_z;
    std::printf("caseA FP32 residual conditional masses: t0=%.12g t1=%.12g t2=%.12g\n", fp32_m0,
                double(r_sums[1]) / fp32_z, fp32_m2);
    CHECK(fp32_m0 > 0.49 && fp32_m0 < 0.51);
    CHECK(fp32_m2 == 0.0);

    const double reject_prob = sum_probs([&] {
        std::vector<double> d(p_ref.size());
        for (size_t i = 0; i < d.size(); ++i) d[i] = q_ref[i] > p_ref[i] ? q_ref[i] - p_ref[i] : 0.0;
        return d;
    }());
    std::printf("caseA rejection probability=%.17g; unconditional mass shift t0=+%.17g "
                "t1=%.17g t2=%.17g\n",
                reject_prob, fp32_m0 * reject_prob,
                (double(r_sums[1]) / fp32_z - ref_r1 / ref_z) * reject_prob,
                (fp32_m2 - ref_r2 / ref_z) * reject_prob);
}

void test_equal_target_threshold_counterexample() {
    const Layout l = make_layout();
    const u32 target_tok0 = l.offsets[0] + 0;
    const u32 target_tok1 = l.offsets[0] + 1;
    const u32 proposal_tok = l.offsets[2] + 0;
    std::array<std::vector<float>, 3> p_rows, q_rows;
    for (int r = 0; r < 3; ++r) {
        p_rows[size_t(r)].assign(size_t(l.sizes[r]), -1024.0f);
        q_rows[size_t(r)].assign(size_t(l.sizes[r]), -1024.0f);
    }
    p_rows[0][target_tok0 - l.offsets[0]] = 0.0f;
    p_rows[0][target_tok1 - l.offsets[0]] = 0.0f;
    q_rows[2][proposal_tok - l.offsets[2]] = 0.0f;

    SampleParams sp;
    sp.temperature = 1.0f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    CHECK(spec_unfiltered(sp));
    const float inv_t = spec_inv_temp(sp.temperature);

    std::array<StatsResult, 3> pst{}, qst{};
    for (int r = 0; r < 3; ++r) {
        pst[size_t(r)] = verify_stats_fp32(p_rows[size_t(r)].data(), u32(l.sizes[r]), inv_t,
                                           proposal_tok, l.offsets[r]);
        qst[size_t(r)] =
            verify_stats_fp32(q_rows[size_t(r)].data(), u32(l.sizes[r]), inv_t, UINT32_MAX, 0);
    }
    ShardedSoftmaxGlobal pg{}, qg{};
    combine_rank_stats(pst, pg);
    combine_rank_stats(qst, qg);
    pg.draft_logit = pst[2].draft_logit;
    pg.has_draft = true;
    CHECK(pg.max_v == 0.0f);
    CHECK(qg.max_v == 0.0f);
    CHECK(pg.sum_v == 2.0);
    CHECK(qg.sum_v == 1.0);

    int q_owner = -1;
    float q_lt = 0.f;
    select_sharded_owner(qg.w, qg.local_sum, 0.123, q_owner, q_lt);
    CHECK(q_owner == 2);
    const SampleResult draft =
        sample_shard_fp32(q_rows[2].data(), u32(l.sizes[2]), l.offsets[2], inv_t, qg.local_max[2],
                          q_lt);
    CHECK(draft.token == proposal_tok);
    const double q_d =
        std::exp(double(q_rows[2][draft.local_idx]) * double(inv_t) - double(qg.max_v)) /
        qg.sum_v;
    CHECK(q_d == 1.0);
    const double p_d =
        std::exp(double(pg.draft_logit) * double(inv_t) - double(pg.max_v)) / pg.sum_v;
    std::printf("caseB draft=%u q_d=%.17g target_draft_logit=%.17g p_d=%.17g (always reject)\n",
                draft.token, q_d, double(pg.draft_logit), p_d);
    CHECK(p_d == 0.0);
    CHECK(!(0.0 * q_d < p_d));

    const u64 step_id = 1;
    const u32 seq_id = 1;
    const u32 emitted = 0;
    const double threshold = 0.5 - 0x1p-27; // 0.4999999925494194
    CHECK(threshold == 0.4999999925494194);
    const u64 top53 = u64(threshold * 0x1p53);
    CHECK(top53 == ((u64(1) << 52) - (u64(1) << 26)));
    CHECK(double(top53) * 0x1p-53 == threshold);

    SampleParams chosen{};
    u64 chosen_rng_seed = 0;
    u64 chosen_out2 = 0;
    bool found = false;
    for (u64 low = 0; low < 2048 && !found; ++low) {
        const u64 out2 = (top53 << 11) | low;
        const u64 state2 = splitmix_finalizer_inv(out2);
        const u64 state1 = state2 - kGamma;
        const u64 rng_seed = state1 - kGamma;
        if (!rng_seed) continue;
        Rng test(rng_seed);
        (void)test.uniform01();
        const double u2 = test.uniform01();
        if (dbits(u2) != dbits(threshold)) continue;
        SampleParams cand{};
        cand.seed = make_sp_seed_for_vrng(rng_seed, step_id, seq_id, emitted);
        if (vrng_seed_for(cand, step_id, seq_id, emitted) != rng_seed) continue;
        found = true;
        chosen = cand;
        chosen_rng_seed = rng_seed;
        chosen_out2 = out2;
        std::printf("caseB seed witness: low11=%" PRIu64 " sp.seed=0x%016" PRIx64
                    " rng_seed=0x%016" PRIx64 " out2=0x%016" PRIx64 "\n",
                    low, u64(chosen.seed), chosen_rng_seed, chosen_out2);
        break;
    }
    CHECK(found);
    if (!found) return;

    Rng vrng(vrng_seed_for(chosen, step_id, seq_id, emitted));
    const double u_accept = vrng.uniform01();
    const double u_res = vrng.uniform01();
    CHECK(dbits(u_res) == dbits(threshold));
    CHECK(!(u_accept * q_d < p_d));
    CHECK(float(u_res) == 0.5f && fbits(float(u_res)) == 0x3f000000u);
    std::printf("caseB verify draws: u_accept=%.17g u_res=%.17g(float=%.9g/0x%08x)\n", u_accept,
                u_res, float(u_res), fbits(float(u_res)));

    ResidualRowParams base{};
    base.inv_t_p = inv_t;
    base.max_p = pg.max_v;
    base.inv_z_p = float(1.0 / pg.sum_v);
    base.inv_t_q = inv_t;
    base.max_q = qg.max_v;
    base.inv_z_q = float(1.0 / qg.sum_v);
    base.local_target = 0.f;
    float r_sums[3];
    for (int r = 0; r < 3; ++r)
        r_sums[r] = residual_sum_fp32(p_rows[size_t(r)].data(), q_rows[size_t(r)].data(),
                                      u32(l.sizes[r]), base);
    std::printf("caseB FP32 residual sums: r0=%.17g r1=%.17g r2=%.17g\n", r_sums[0], r_sums[1],
                r_sums[2]);
    CHECK(r_sums[0] == 1.0f);
    CHECK(r_sums[1] == 0.0f);
    CHECK(r_sums[2] == 0.0f);

    const double rw[3] = {double(r_sums[0]), double(r_sums[1]), double(r_sums[2])};
    int owner = -1;
    float local_target = 0.f;
    select_sharded_owner(rw, r_sums, u_res, owner, local_target);
    std::printf("caseB residual owner=%d local_target=%.17g(0x%08x exact rem=%.17g)\n", owner,
                local_target, fbits(local_target), u_res * (rw[0] + rw[1] + rw[2]));
    CHECK(owner == 0);
    CHECK(fbits(local_target) == 0x3f000000u);

    ResidualRowParams rp = base;
    rp.local_target = local_target;
    const SampleResult picked =
        sample_residual_fp32(p_rows[0].data(), q_rows[0].data(), u32(l.sizes[0]), l.offsets[0],
                             rp);
    std::printf("caseB FP32 residual sample token=%u (local_idx=%u, expected exact first=%u)\n",
                picked.token, picked.local_idx, target_tok0);
    CHECK(picked.token == target_tok1);

    std::vector<float> full_p(size_t(kVocab), -1024.0f), full_q(size_t(kVocab), -1024.0f);
    full_p[target_tok0] = 0.0f;
    full_p[target_tok1] = 0.0f;
    full_q[proposal_tok] = 0.0f;
    const auto p_ref = double_probs(full_p, 1.0f);
    const auto q_ref = double_probs(full_q, 1.0f);
    const auto r_ref = residual_probs(p_ref, q_ref);
    const double ref_z = sum_probs(r_ref);
    const u32 ref_pick = sample_double_cdf(r_ref, u_res);
    std::printf("caseB double reference: p(target)=[%.17g,%.17g] residual z=%.17g pick=%u\n",
                p_ref[target_tok0], p_ref[target_tok1], ref_z, ref_pick);
    CHECK(ref_pick == target_tok0);
    CHECK(p_ref[target_tok0] == 0.5 && p_ref[target_tok1] == 0.5);
    CHECK(r_ref[target_tok0] == 0.5 && r_ref[target_tok1] == 0.5);
    CHECK(sample_double_cdf(r_ref, 0.5) == target_tok1);

    // Same float cast in the bonus/draft k_logits_sample_shard path.
    int b_owner = -1;
    float b_lt = 0.f;
    select_sharded_owner(pg.w, pg.local_sum, u_res, b_owner, b_lt);
    CHECK(b_owner == 0);
    CHECK(fbits(b_lt) == fbits(1.0f));
    const SampleResult bonus =
        sample_shard_fp32(p_rows[0].data(), u32(l.sizes[0]), l.offsets[0], inv_t, pg.local_max[0],
                          b_lt);
    std::printf("caseB bonus/shard path: local_target=%.9g(0x%08x) picks=%u (double target CDF=%u)\n",
                b_lt, fbits(b_lt), bonus.token, target_tok0);
    CHECK(bonus.token == target_tok1);

    // Scan order matters: moving the second equal target token to local column 2 makes it the
    // winner on the same rounded threshold, while the exact first active token is still token 0.
    std::array<std::vector<float>, 3> p_alt, q_alt;
    for (int r = 0; r < 3; ++r) {
        p_alt[size_t(r)].assign(size_t(l.sizes[r]), -1024.0f);
        q_alt[size_t(r)].assign(size_t(l.sizes[r]), -1024.0f);
    }
    p_alt[0][0] = 0.0f;
    p_alt[0][2] = 0.0f;
    q_alt[2][0] = 0.0f;
    std::array<StatsResult, 3> pst_alt{}, qst_alt{};
    for (int r = 0; r < 3; ++r) {
        pst_alt[size_t(r)] = verify_stats_fp32(p_alt[size_t(r)].data(), u32(l.sizes[r]), inv_t,
                                               proposal_tok, l.offsets[r]);
        qst_alt[size_t(r)] =
            verify_stats_fp32(q_alt[size_t(r)].data(), u32(l.sizes[r]), inv_t, UINT32_MAX, 0);
    }
    ShardedSoftmaxGlobal pg_alt{}, qg_alt{};
    combine_rank_stats(pst_alt, pg_alt);
    combine_rank_stats(qst_alt, qg_alt);
    ResidualRowParams alt_base = base;
    alt_base.max_p = pg_alt.max_v;
    alt_base.inv_z_p = float(1.0 / pg_alt.sum_v);
    alt_base.max_q = qg_alt.max_v;
    alt_base.inv_z_q = float(1.0 / qg_alt.sum_v);
    float alt_sums[3];
    for (int r = 0; r < 3; ++r)
        alt_sums[r] = residual_sum_fp32(p_alt[size_t(r)].data(), q_alt[size_t(r)].data(),
                                        u32(l.sizes[r]), alt_base);
    const double alt_rw[3] = {double(alt_sums[0]), double(alt_sums[1]), double(alt_sums[2])};
    int alt_owner = -1;
    float alt_lt = 0.f;
    select_sharded_owner(alt_rw, alt_sums, u_res, alt_owner, alt_lt);
    ResidualRowParams alt_rp = alt_base;
    alt_rp.local_target = alt_lt;
    const SampleResult alt_pick =
        sample_residual_fp32(p_alt[0].data(), q_alt[0].data(), u32(l.sizes[0]), l.offsets[0],
                             alt_rp);
    std::printf("caseB ordering check: equal targets at local cols 0,2 -> picks=%u (exact first=0)\n",
                alt_pick.token);
    CHECK(alt_owner == 0 && alt_lt == 0.5f);
    CHECK(alt_pick.local_idx == 2u);
    CHECK(alt_pick.token == l.offsets[0] + 2u);
}

void test_libm_and_native_limits() {
    const float logit = -0x1p-26f;
    const float inv_z_p = float(1.0 / (std::exp(-0x1p-26) + 1.0 + std::exp(-6.1875)));
    const float inv_z_q = float(1.0 / (1.0 + 1.0 + std::exp(-6.1875)));
    const float e0 = expf(logit);
    const float e2 = expf(-6.1875f);
    std::printf("limits host expf(-2^-26)=0x%08x expf(-6.1875)=0x%08x inv_z_p=0x%08x inv_z_q=0x%08x\n",
                fbits(e0), fbits(e2), fbits(inv_z_p), fbits(inv_z_q));
    for (int d = -1; d <= 1; ++d) {
        const float ce0 = d == 0 ? e0 : f32_next(e0, d);
        const float pc0 = ce0 * inv_z_p;
        const float qc0 = 1.0f * inv_z_q;
        const float w0 = fmaxf(pc0 - qc0, 0.f);
        const float ce2 = d == 0 ? e2 : f32_next(e2, d);
        const float pc2 = ce2 * inv_z_p;
        const float qc2 = ce2 * inv_z_q;
        const float w2 = fmaxf(pc2 - qc2, 0.f);
        std::printf("limits expf +/-%d ULP: token0 w=%.9g(0x%08x) token2 pc=0x%08x qc=0x%08x w=%.9g\n",
                    d, w0, fbits(w0), fbits(pc2), fbits(qc2), w2);
    }
    CHECK(e0 == 1.0f);
    CHECK(e2 * inv_z_p == e2 * inv_z_q);

    float g_hi = 0.f;
    u64 g_h = 0;
    for (u64 i = 0; i < 100000; ++i) {
        const u64 h = 0xC000000000000000ULL + i * 0x100000000000ULL;
        const float g = gumbel_noise_fp32(h);
        if (g >= 0.5f && std::isfinite(g)) {
            g_hi = g;
            g_h = h;
            break;
        }
    }
    CHECK(g_hi >= 0.5f);
    const float score = logit * 1.0f + g_hi;
    std::printf("limits native FP32 gumbel: h=%" PRIu64 " g=%.9g score=%.9g erased=%d\n",
                g_h, g_hi, score, int(score == g_hi));
    CHECK(score == g_hi);
}

} // namespace

int main() {
    test_layout_and_modes();
    test_primary_residual_counterexample();
    test_equal_target_threshold_counterexample();
    test_libm_and_native_limits();
    std::printf("summary checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
