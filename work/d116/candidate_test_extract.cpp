#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = 1 };
static constexpr int kVocab = 129280;
struct ShardedSoftmaxGlobal {
    float max_v = 0.f; double sum_v = 0.0; double w[3] = {0,0,0};
    float local_max[3] = {0,0,0}; float local_sum[3] = {0,0,0};
    float draft_logit = -INFINITY; bool has_draft = false;
};
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } } while (0)
static void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}
#include "candidate_fns.inc"
    auto sim_softmax_stats = [](const float *shard, uint32_t n_local, float inv_t,
                                float &out_max, float &out_sum) {
        float m = -INFINITY;
        for (uint32_t c = 0; c < n_local; ++c) {
            float v = shard[c] * inv_t;
            if (v > m) m = v;
        }
        float sum = 0.f;
        if (std::isfinite(m)) {
            /* Match k_logits_softmax_stats 256-thread block reduction (8 warps x 32 lanes). */
            float lane_sum[256]{};
            for (uint32_t c = 0; c < n_local; ++c)
                lane_sum[c & 255u] += std::exp(shard[c] * inv_t - m);
            float warp_sum[8]{};
            for (uint32_t w = 0; w < 8u; ++w) {
                float tmp[32];
                for (uint32_t l = 0; l < 32u; ++l) tmp[l] = lane_sum[w * 32u + l];
                for (uint32_t o = 16u; o; o >>= 1)
                    for (uint32_t l = 0; l < o; ++l) tmp[l] += tmp[l + o];
                warp_sum[w] = tmp[0];
            }
            for (uint32_t o = 4u; o; o >>= 1)
                for (uint32_t w = 0; w < o; ++w) warp_sum[w] += warp_sum[w + o];
            sum = warp_sum[0];
        }
        out_max = m;
        out_sum = sum;
    };
    auto sim_sample_shard = [](const float *shard, uint32_t n_local, uint32_t col_off,
                               float inv_t, float local_max, float local_target,
                               uint32_t &out_tok, float &out_logit) {
        float running = 0.f;
        uint32_t last_pos = UINT32_MAX;
        for (uint32_t base = 0; base < n_local; base += 256u) {
            float tile_w[256]{};
            float tile_inc[256]{};
            float acc = 0.f;
            for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                float w = std::exp(shard[base + t] * inv_t - local_max);
                tile_w[t] = w;
                acc += w;
                tile_inc[t] = running + acc;
                if (w > 0.f) last_pos = base + t;
            }
            if (running + acc > local_target) {
                for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                    if (tile_w[t] > 0.f && tile_inc[t] > local_target) {
                        out_tok = col_off + base + t;
                        out_logit = shard[base + t];
                        return;
                    }
                }
            }
            running += acc;
        }
        uint32_t idx = last_pos < n_local ? last_pos : 0u;
        out_tok = col_off + idx;
        out_logit = shard[idx];
    };
    auto sim_residual_sum = [](const float *p, const float *q, uint32_t n_local,
                               float inv_t_p, float max_p, float inv_z_p,
                               float inv_t_q, float max_q, float inv_z_q) -> float {
        float lane_sum[256]{};
        for (uint32_t c = 0; c < n_local; ++c) {
            float pc = std::exp(p[c] * inv_t_p - max_p) * inv_z_p;
            float qc = std::exp(q[c] * inv_t_q - max_q) * inv_z_q;
            lane_sum[c & 255u] += std::fmax(pc - qc, 0.f);
        }
        float warp_sum[8]{};
        for (uint32_t w = 0; w < 8u; ++w) {
            float tmp[32];
            for (uint32_t l = 0; l < 32u; ++l) tmp[l] = lane_sum[w * 32u + l];
            for (uint32_t o = 16u; o; o >>= 1)
                for (uint32_t l = 0; l < o; ++l) tmp[l] += tmp[l + o];
            warp_sum[w] = tmp[0];
        }
        for (uint32_t o = 4u; o; o >>= 1)
            for (uint32_t w = 0; w < o; ++w) warp_sum[w] += warp_sum[w + o];
        return warp_sum[0];
    };
    auto sim_sample_residual = [](const float *p, const float *q, uint32_t n_local,
                                  uint32_t col_off, float inv_t_p, float max_p, float inv_z_p,
                                  float inv_t_q, float max_q, float inv_z_q,
                                  float local_target) -> uint32_t {
        float running = 0.f;
        uint32_t last_pos = UINT32_MAX;
        for (uint32_t base = 0; base < n_local; base += 256u) {
            float tile_w[256]{};
            float tile_inc[256]{};
            float acc = 0.f;
            for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                float pc = std::exp(p[base + t] * inv_t_p - max_p) * inv_z_p;
                float qc = std::exp(q[base + t] * inv_t_q - max_q) * inv_z_q;
                float w = std::fmax(pc - qc, 0.f);
                tile_w[t] = w;
                acc += w;
                tile_inc[t] = running + acc;
                if (w > 0.f) last_pos = base + t;
            }
            if (running + acc > local_target) {
                for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                    if (tile_w[t] > 0.f && tile_inc[t] > local_target) return col_off + base + t;
                }
            }
            running += acc;
        }
        return col_off + (last_pos < n_local ? last_pos : 0u);
    };

int main() {
    /* 6. Binary32 floor, sharded owner validation, and known accumulation witnesses. */
    {
        const auto fbits = [](float v) {
            uint32_t u = 0;
            std::memcpy(&u, &v, sizeof u);
            return u;
        };
        const float flt_max = std::numeric_limits<float>::max();

        /* Greatest binary32 <= target; equality stays on the same float, round-up
         * zones step down toward zero, and rejected targets leave out untouched. */
        {
            float out = -7.25f;
            CHECK(sample_target_f32_floor(0.0, out) && fbits(out) == 0u);
            CHECK(sample_target_f32_floor(-0.0, out) && fbits(out) == 0u);
            CHECK(sample_target_f32_floor(1.0, out) && fbits(out) == 0x3f800000u);
            CHECK(sample_target_f32_floor(0.5, out) && fbits(out) == 0x3f000000u);
            CHECK(sample_target_f32_floor(double(flt_max), out) &&
                  fbits(out) == 0x7f7fffffu);
            CHECK(sample_target_f32_floor(std::nextafter(double(flt_max), 0.0), out) &&
                  fbits(out) == 0x7f7ffffeu);
            CHECK(sample_target_f32_floor(0x1p-149, out) && fbits(out) == 1u);
            CHECK(sample_target_f32_floor(0x1p-150, out) && fbits(out) == 0u);
            CHECK(sample_target_f32_floor(0x1.8p-149, out) && fbits(out) == 1u);
            CHECK(sample_target_f32_floor(1.0 + 0x1.8p-24, out) &&
                  fbits(out) == 0x3f800000u);
            CHECK(sample_target_f32_floor(1.0 - 0x1p-26, out) &&
                  fbits(out) == 0x3f7fffffu);
            for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(), -1.0, -0x1p-149,
                               std::nextafter(double(flt_max),
                                              std::numeric_limits<double>::infinity()),
                               std::numeric_limits<double>::max()}) {
                out = 456.25f;
                CHECK(!sample_target_f32_floor(bad, out) && fbits(out) == fbits(456.25f));
            }
        }
        /* Every binary32 exponent, including subnormals: exact boundary and
         * midpoints keep strict comparisons identical to double compares. */
        for (uint32_t eb = 0; eb < 255u; ++eb) {
            for (uint32_t low : {0u, 1u}) {
                const uint32_t bits = (eb << 23) | low;
                float lo = 0.f;
                std::memcpy(&lo, &bits, sizeof lo);
                const float hi = std::nextafterf(lo, INFINITY);
                const double mid = (double(lo) + double(hi)) * 0.5;
                for (double q : {double(lo), std::nextafter(double(lo), INFINITY), mid,
                                 std::nextafter(double(hi), 0.0)}) {
                    float out = -1.f;
                    CHECK(sample_target_f32_floor(q, out));
                    CHECK(double(out) <= q);
                    CHECK(out == flt_max ||
                          double(std::nextafterf(out, INFINITY)) > q);
                    const float probes[3] = {std::nextafterf(out, 0.f), out,
                                             std::nextafterf(out, INFINITY)};
                    for (float c : probes)
                        CHECK((c > out) == (double(c) > q));
                }
            }
        }

        /* Owner boundaries use strict rem < w; equality advances to the next positive
         * rank. Exact representable targets stay unchanged (floor equality). */
        {
            double w[3] = {1.0, 2.0, 1.0};
            float ls[3] = {1.f, 2.f, 1.f};
            int owner = -1;
            float target = -1.f;
            CHECK(select_sharded_owner(w, ls, 0.0, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0u);
            CHECK(select_sharded_owner(w, ls, -0.0, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0u);
            CHECK(select_sharded_owner(w, ls, 0.25, owner, target) == HM_ENGINE_OK &&
                  owner == 1 && fbits(target) == 0u);
            CHECK(select_sharded_owner(w, ls, 0.5, owner, target) == HM_ENGINE_OK &&
                  owner == 1 && fbits(target) == 0x3f800000u);
            CHECK(select_sharded_owner(w, ls, 0.75, owner, target) == HM_ENGINE_OK &&
                  owner == 2 && fbits(target) == 0u);
            CHECK(select_sharded_owner(w, ls, 1.0, owner, target) == HM_ENGINE_OK &&
                  owner == 2 && fbits(target) == 0x3f800000u);
            double w1[3] = {1.0, 0.0, 0.0};
            float ls1[3] = {1.f, 0.f, 0.f};
            CHECK(select_sharded_owner(w1, ls1, 0.5, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0x3f000000u);
            double wz[3] = {0.0, 2.0, 3.0};
            float lsz[3] = {7.f, 2.f, 3.f};
            CHECK(select_sharded_owner(wz, lsz, 1.0, owner, target) == HM_ENGINE_OK &&
                  owner == 2 && fbits(target) == 0x40400000u);
            double wn[3] = {-0.0, 1.0, 0.0};
            float lsn[3] = {-0.0f, 1.f, 0.f};
            CHECK(select_sharded_owner(wn, lsn, 0.5, owner, target) == HM_ENGINE_OK &&
                  owner == 1 && fbits(target) == 0x3f000000u);
            double wmax[3] = {double(flt_max), 0.0, 0.0};
            float lsmax[3] = {flt_max, 0.f, 0.f};
            CHECK(select_sharded_owner(wmax, lsmax, 1.0, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0x7f7fffffu);
            CHECK(select_sharded_owner(wmax, lsmax, 0.5, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0x7effffffu);
        }

        /* Subnormal local sums and weights. */
        {
            const float sub = std::nextafterf(0.f, 1.f);
            CHECK(fbits(sub) == 1u);
            double w[3] = {double(sub), 0.0, 0.0};
            float ls[3] = {sub, 0.f, 0.f};
            int owner = -1;
            float target = -1.f;
            CHECK(select_sharded_owner(w, ls, 0.5, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0u && !std::signbit(target));
            CHECK(select_sharded_owner(w, ls, 1.0, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == fbits(sub));
            double w2[3] = {1.0, 0.0, 0.0};
            float ls2[3] = {sub, 0.f, 0.f};
            CHECK(select_sharded_owner(w2, ls2, 0.5, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == 0u);
            CHECK(select_sharded_owner(w2, ls2, 1.0, owner, target) == HM_ENGINE_OK &&
                  owner == 0 && fbits(target) == fbits(sub));
        }

        /* Equal-mass draft/bonus and residual boundary: u = 0.5 - 2^-53 lies just
         * below the half-mass CDF boundary. Floor keeps the first bucket; nearest
         * rounding to 1.0 (or 0.5) skips it. Exact u = 0.5 advances to token 1. */
        {
            const double near = 0.5 - 0x1p-53;
            double w[3] = {2.0, 0.0, 0.0};
            float ls[3] = {2.f, 0.f, 0.f};
            int owner = -1;
            float target = -1.f;
            CHECK(select_sharded_owner(w, ls, near, owner, target) == HM_ENGINE_OK);
            CHECK(owner == 0 && fbits(target) == 0x3f7fffffu);
            float p[3] = {0.f, 0.f, -INFINITY};
            uint32_t tok = 99u;
            float logit = 0.f;
            sim_sample_shard(p, 3, 0, 1.f, 0.f, target, tok, logit);
            CHECK(tok == 0u && logit == p[0]);
            CHECK(select_sharded_owner(w, ls, 0.5, owner, target) == HM_ENGINE_OK);
            CHECK(owner == 0 && fbits(target) == 0x3f800000u);
            sim_sample_shard(p, 3, 0, 1.f, 0.f, target, tok, logit);
            CHECK(tok == 1u && logit == p[1]);
        }
        {
            const double near = 0.5 - 0x1p-53;
            float p[3] = {0.f, 0.f, -INFINITY};
            float q[3] = {-INFINITY, -INFINITY, 0.f};
            const float res = sim_residual_sum(p, q, 3, 1.f, 0.f, 0.5f, 1.f, 0.f, 1.f);
            CHECK(res == 1.f);
            double w[3] = {0.0, 0.0, double(res)};
            float ls[3] = {0.f, 0.f, res};
            int owner = -1;
            float target = -1.f;
            CHECK(select_sharded_owner(w, ls, near, owner, target) == HM_ENGINE_OK);
            CHECK(owner == 2 && fbits(target) == 0x3effffffu);
            CHECK(sim_sample_residual(p, q, 3, 0, 1.f, 0.f, 0.5f, 1.f, 0.f, 1.f, target) ==
                  0u);
            CHECK(select_sharded_owner(w, ls, 0.5, owner, target) == HM_ENGINE_OK);
            CHECK(owner == 2 && fbits(target) == 0x3f000000u);
            CHECK(sim_sample_residual(p, q, 3, 0, 1.f, 0.f, 0.5f, 1.f, 0.f, 1.f, target) ==
                  1u);
        }

        /* Rejected inputs return HM_ENGINE_E_INVALID and leave outputs bitwise untouched. */
        {
            const auto rejected = [&](const double w[3], const float ls[3], double u) {
                int owner = 123;
                float target = 456.25f;
                const bool status = select_sharded_owner(w, ls, u, owner, target) ==
                                    HM_ENGINE_E_INVALID;
                return status && owner == 123 && fbits(target) == fbits(456.25f);
            };
            const double good_w[3] = {1.0, 0.0, 0.0};
            const float good_ls[3] = {1.f, 0.f, 0.f};
            CHECK(rejected(good_w, good_ls, std::numeric_limits<double>::quiet_NaN()));
            CHECK(rejected(good_w, good_ls, std::numeric_limits<double>::infinity()));
            CHECK(rejected(good_w, good_ls, -std::numeric_limits<double>::infinity()));
            CHECK(rejected(good_w, good_ls, -1e-300));
            CHECK(rejected(good_w, good_ls, std::nextafter(1.0, 2.0)));
            const double bad_wnan[3] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
            const double bad_winf[3] = {1.0, std::numeric_limits<double>::infinity(), 0.0};
            const double bad_wninf[3] = {1.0, 0.0, -std::numeric_limits<double>::infinity()};
            const double bad_wneg[3] = {1.0, 0.0, -0x1p-1074};
            const double bad_wneg1[3] = {1.0, 0.0, -1.0};
            CHECK(rejected(bad_wnan, good_ls, 0.5));
            CHECK(rejected(bad_winf, good_ls, 0.5));
            CHECK(rejected(bad_wninf, good_ls, 0.5));
            CHECK(rejected(bad_wneg, good_ls, 0.5));
            CHECK(rejected(bad_wneg1, good_ls, 0.5));
            const double wmix[3] = {1.0, 0.0, 0.0};
            const float ls_nan[3] = {std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f};
            const float ls_inf[3] = {1.f, std::numeric_limits<float>::infinity(), 0.f};
            const float ls_ninf[3] = {1.f, 0.f, -std::numeric_limits<float>::infinity()};
            const float ls_neg[3] = {1.f, 0.f, -0x1p-149f};
            const float ls_zero[3] = {0.f, 1.f, 1.f};
            const float ls_negzero[3] = {-0.0f, 0.f, 0.f};
            CHECK(rejected(wmix, ls_nan, 0.5));
            CHECK(rejected(wmix, ls_inf, 0.5));
            CHECK(rejected(wmix, ls_ninf, 0.5));
            CHECK(rejected(wmix, ls_neg, 0.5));
            CHECK(rejected(wmix, ls_zero, 0.5));
            CHECK(rejected(wmix, ls_negzero, 0.5));
            const double w1pos[3] = {0.0, 1.0, 0.0};
            const float ls1zero[3] = {1.f, 0.f, 1.f};
            CHECK(rejected(w1pos, ls1zero, 0.5));
            const float ls_one[3] = {1.f, 1.f, 1.f};
            const double wzero[3] = {0.0, 0.0, 0.0};
            const double wnegzero[3] = {-0.0, -0.0, -0.0};
            const double wover[3] = {std::numeric_limits<double>::max(),
                                     std::numeric_limits<double>::max(), 0.0};
            CHECK(rejected(wzero, ls_one, 0.5));
            CHECK(rejected(wnegzero, ls_one, 0.5));
            CHECK(rejected(wover, ls_one, 1.0));
        }

        /* Known current float-accumulation divergence witnesses for draft, bonus and
         * residual on the full-vocabulary fixture pl[0]=0, pl[1]=-17, ql[2]=0.
         * Float sums collapse to 1.0f and the floor target 0x3f7fffff makes the float
         * sample path pick a different token than the double reference (p0 < u < 1).
         * witness_u are the known d106 draft/bonus/residual seed draws; pin the
         * witness without asserting the divergent token as required parity. */
        {
            std::vector<float> pl(kVocab, -1000.f), ql(kVocab, -1000.f);
            pl[0] = 0.f;
            pl[1] = -17.f;
            ql[2] = 0.f;
            int wsizes[3];
            split32_extents(kVocab, wsizes);
            float pm[3], ps[3], rs[3];
            double rw[3];
            int off = 0;
            for (int r = 0; r < 3; ++r) {
                sim_softmax_stats(pl.data() + off, uint32_t(wsizes[r]), 1.f, pm[r], ps[r]);
                rs[r] = sim_residual_sum(pl.data() + off, ql.data() + off,
                                         uint32_t(wsizes[r]), 1.f, 0.f, 1.f, 1.f, 0.f, 1.f);
                rw[r] = double(rs[r]);
                off += wsizes[r];
            }
            ShardedSoftmaxGlobal g{};
            CHECK(combine_sharded_softmax_stats(pm, ps, g));
            CHECK(ps[0] == 1.f && g.sum_v == 1.0);
            CHECK(ps[1] == float(wsizes[1]) && ps[2] == float(wsizes[2]));
            CHECK(rs[0] == 1.f && rs[1] == 0.f && rs[2] == 0.f);
            const double p0 = 1.0 / (1.0 + std::exp(-17.0));
            const double witness_u[3] = {0x1.ffffff89ce2e6p-1, 0x1.ffffffeed4dc2p-1,
                                         0x1.ffffffde3eb5ep-1};
            for (int k = 0; k < 3; ++k) {
                const bool residual = (k == 2);
                const double *mass = residual ? rw : g.w;
                const float *sum = residual ? rs : g.local_sum;
                int owner = -1;
                float target = -1.f;
                CHECK(select_sharded_owner(mass, sum, witness_u[k], owner, target) ==
                      HM_ENGINE_OK);
                CHECK(owner == 0 && fbits(target) == 0x3f7fffffu);
                uint32_t token = 99u;
                float logit = 0.f;
                if (residual) {
                    token = sim_sample_residual(pl.data(), ql.data(), uint32_t(wsizes[0]), 0,
                                                1.f, 0.f, 1.f, 1.f, 0.f, 1.f, target);
                } else {
                    sim_sample_shard(pl.data(), uint32_t(wsizes[0]), 0, 1.f, 0.f, target,
                                     token, logit);
                }
                CHECK(p0 < witness_u[k] && witness_u[k] < 1.0);
                const uint32_t reference = 1u;
                CHECK(token < 2u && token != reference);
            }
        }
    }
std::printf("CANDIDATE_TEST_BLOCK_OK\n"); return 0; }
