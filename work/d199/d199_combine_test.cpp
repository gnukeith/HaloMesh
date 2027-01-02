// D199 source-bound host test: folded routed+shared combine ordering at the
// rank ownership boundary.  Compiles against verbatim Q/e224 d175_layout.hpp
// and M hm_ml5_loader.cpp.  Synthetic weights/partials only; no real payload.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "d199_combine.hpp"
#include "hm_ml5_loader.h"

using namespace d199;
static long g_checks = 0, g_fail = 0;
static void check(bool ok, const char* why) {
    g_checks++;
    if (!ok) {
        g_fail++;
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}
static u32 fb(float f) { return d175::f32_bits(f); }
static float bf(u32 bits16) { return d175::expand_bf16(u16(bits16)); }
static u16 b16(float f) { return d175::bf16_from_f32_rne(f); }

static u32 g_seed = 0xD1990011u;
static u32 rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}
static float rnd_bf_val(int emin = -8, int emax = 3) {
    u32 r = rnd();
    if ((r & 63u) == 0u) return 0.0f;
    const int e = emin + int((r >> 12) % u32(emax - emin + 1));
    const u32 mant = (r >> 5) & 0x7Fu;
    const u32 bits = (u32((r >> 24) & 1u) << 31) | (u32(e + 127) << 23) |
                     (mant << 16);
    return d175::bits_f32(bits);
}
static void fill_rand_bf16(std::vector<u16>& v, int emin = -8, int emax = 3) {
    for (u16& x : v) x = b16(rnd_bf_val(emin, emax));
}

// Independent scalar contract check (same equations, no d175 helper calls
// except f32_add/bf16 RNE which pin IEEE/canonical semantics).
static void ref_shared_order(const Ownership& o, u32 T, u32 N, u32 S,
                             const std::vector<std::vector<float>>& p,
                             u16* out) {
    const size_t cnt = size_t(T) * N;
    for (size_t i = 0u; i < cnt; ++i) {
        std::vector<float> rp(o.ranks);
        for (u32 r = 0u; r < o.ranks; ++r) {
            std::vector<float> v(S);
            for (u32 s = 0u; s < S; ++s) v[s] = p[r][size_t(s) * cnt + i];
            u32 n = S;
            while (n > 1u) {
                for (u32 k = 0u; k < n / 2u; ++k)
                    v[k] = d175::f32_add(v[2u * k], v[2u * k + 1u]);
                n /= 2u;
            }
            rp[r] = v[0];
        }
        float acc = rp[0];
        for (u32 r = 1u; r < o.ranks; ++r) acc = d175::f32_add(acc, rp[r]);
        out[i] = d175::bf16_from_f32_rne(acc);
    }
}

static std::vector<std::vector<float>> make_partials(const Ownership& o, u32 T,
                                                     u32 N, u32 S) {
    const size_t cnt = size_t(T) * N;
    std::vector<std::vector<float>> p(o.ranks);
    for (u32 r = 0u; r < o.ranks; ++r) {
        p[r].resize(size_t(S) * cnt);
        for (u32 s = 0u; s < S; ++s)
            for (size_t i = 0u; i < cnt; ++i)
                p[r][size_t(s) * cnt + i] = rnd_bf_val(-12, 2);
    }
    return p;
}

static void global_combine_ref(const Ownership& o, u32 T, u32 streams,
                               const u16* streams_glob, const u16* shared_full,
                               const u16* routed_full, bool reduce_update,
                               const float* wl, const float* rl, float mf,
                               u16* out_full) {
    const size_t cnt = size_t(T) * o.hidden;
    std::vector<u16> primary(cnt), extra(cnt);
    for (size_t i = 0u; i < cnt; ++i) {
        if (reduce_update) {
            primary[i] = shared_full[i];
            extra[i] = routed_full[i];
        } else {
            primary[i] = routed_full[i];
            extra[i] = shared_full[i];
        }
    }
    d175::wide_write_fused(streams_glob, primary.data(), extra.data(), wl, rl,
                           T, o.hidden, streams, mf, out_full);
}

static u64 distributed_combine(const Ownership& o, u32 T, u32 streams,
                               const std::vector<u16>& streams_glob,
                               const u16* shared_full, const u16* routed_full,
                               bool reduce_update, const float* wl,
                               const float* rl, float mf,
                               std::vector<u16>& out_global,
                               std::vector<std::vector<u16>>* routed_slices = nullptr) {
    out_global.assign(size_t(T) * streams * o.hidden, 0xCDCDu);
    if (routed_slices) {
        routed_slices->assign(o.ranks, {});
        for (u32 r = 0u; r < o.ranks; ++r)
            (*routed_slices)[r].resize(size_t(T) * o.row_own.count[r]);
    }
    u64 updates = 0u;
    for (u32 r = 0u; r < o.ranks; ++r) {
        const u32 r0 = o.row_own.begin[r], nr = o.row_own.count[r];
        std::vector<u16> slice(size_t(T) * nr);
        for (u32 t = 0u; t < T; ++t)
            for (u32 i = 0u; i < nr; ++i)
                slice[size_t(t) * nr + i] = routed_full[size_t(t) * o.hidden + r0 + i];
        if (routed_slices) (*routed_slices)[r] = slice;
        std::vector<u16> out_loc(size_t(T) * streams * nr);
        CombineCost cc;
        BranchView sv = make_shared_view(o, shared_full, T);
        BranchView rv = make_routed_view(o, r, slice.data(), T);
        const u32 e = combine_rank_fused(o, r, T, streams, streams_glob.data(), sv, rv,
                                         reduce_update, wl, rl, mf, out_loc.data(), &cc);
        check(e == kOk, "distributed combine valid placement");
        check(cc.extra_launches == 0u, "combine folded no extra launch");
        check(cc.updates == u64(T) * nr, "combine updates count");
        updates += cc.updates;
        for (u32 t = 0u; t < T; ++t)
            for (u32 s = 0u; s < streams; ++s)
                for (u32 i = 0u; i < nr; ++i)
                    out_global[(size_t(t) * streams + s) * o.hidden + r0 + i] =
                        out_loc[(size_t(t) * streams + s) * nr + i];
    }
    return updates;
}


int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <params.json> <bench.txt> <mode:run>\n", argv[0]);
        return 2;
    }
    const std::string params_path = argv[1], bench_path = argv[2];
    std::printf("d199 source-bound host test (strict f32, core local)\n");

    // ---------------- 1. params + ownership --------------------------------
    hml5::Loader L;
    check(L.load_spec_file(params_path) == hml5::ST_OK, "M loader parses params.json");
    check(L.spec.dim == 5632u && L.spec.n_layers == 92u, "params dim/layers");
    check(L.spec.n_experts == 512u && L.spec.expert_hidden == 7168u &&
              L.spec.expert_latent == 1536u && L.spec.n_shared_experts == 1u,
          "params MoE geometry");
    check(L.spec.dense_hidden == 22528u && L.spec.n_residuals == 3u, "params dense/residual");
    check(L.spec.pattern.size() == 92u, "pattern length");
    {
        u32 cM = 0, cE = 0, cS = 0, cH = 0;
        for (char c : L.spec.pattern) {
            cM += c == 'M';
            cE += c == 'E';
            cS += c == '*';
            cH += c == '-';
        }
        check(cM == 40u && cE == 36u && cS == 12u && cH == 4u, "pattern counts");
    }
    {
        std::ifstream f(params_path);
        std::string s((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
        check(s.find("\"routed_scale\": 3.16") != std::string::npos, "routed_scale 3.16");
        check(s.find("\"num_experts_per_tok\": 10") != std::string::npos, "topk 10");
        check(s.find("\"squared_relu_tanh_clamp_scale\": 16.0") != std::string::npos,
              "clamp 16");
        check(s.find("\"max_forget\": 0.1") != std::string::npos, "max_forget 0.1");
        check(s.find("\"num_residuals\": 3") != std::string::npos, "streams 3");
    }
    const Ownership own = Ownership::production();
    check(own.ranks == 3u && own.experts == 512u && own.hidden == 5632u &&
              own.shared_kg == 7168u, "prod ownership constants");
    check(own.expert_own.count[0] == 171u && own.expert_own.count[1] == 171u &&
              own.expert_own.count[2] == 170u, "experts per rank 171/171/170");
    check(own.row_own.count[0] == 1878u && own.row_own.count[1] == 1877u &&
              own.row_own.count[2] == 1877u, "routed rows 1878/1877/1877");
    check(own.shared_klen[0] == 2432u && own.shared_klen[1] == 2432u &&
              own.shared_klen[2] == 2304u, "shared K 2432/2432/2304");
    check(own.shared_glen[0] == 76u && own.shared_glen[1] == 76u &&
              own.shared_glen[2] == 72u && own.shared_groups_total() == 224u,
          "shared blocks 76/76/72 sum 224");
    for (u32 R = 1u; R <= 8u; ++R) {
        Partition ep = even_partition(512u, R), rp = even_partition(5632u, R);
        u32 es = 0, rs = 0;
        for (u32 r = 0u; r < R; ++r) {
            es += ep.count[r];
            rs += rp.count[r];
            if (r) {
                check(ep.begin[r] == ep.begin[r - 1] + ep.count[r - 1], "expert partition contiguous");
                check(rp.begin[r] == rp.begin[r - 1] + rp.count[r - 1], "row partition contiguous");
            }
        }
        check(es == 512u && rs == 5632u, "even_partition sums");
        for (u32 e = 0u; e < 512u; e += 37u) {
            check(owner_of(ep, e) < R, "expert owner in range");
        }
    }
    // Boundary ownership spans.
    check(own.expert_owner(0u) == 0u && own.expert_owner(170u) == 0u &&
              own.expert_owner(171u) == 1u && own.expert_owner(341u) == 1u &&
              own.expert_owner(342u) == 2u && own.expert_owner(511u) == 2u,
          "expert ownership boundaries");
    for (u32 r = 0u; r < 3u; ++r) {
        std::printf("OWN rank=%u experts=[%u,%u) rows=[%u,%u) sharedK=[%u,%u) blocks=%u\n",
                    r, own.expert_own.begin[r], own.expert_own.begin[r] + own.expert_own.count[r],
                    own.row_own.begin[r], own.row_own.begin[r] + own.row_own.count[r],
                    own.shared_k0[r], own.shared_k0[r] + own.shared_klen[r], own.shared_glen[r]);
    }

    // ---------------- 2. split/rank ordering sweep -------------------------
    const u32 Ts[4] = {1u, 2u, 4u, 8u};
    const u32 Ss[4] = {1u, 2u, 4u, 8u};
    u64 sweep_cases = 0u, sweep_diffs = 0u;
    for (u32 T : Ts) {
        for (u32 S : Ss) {
            auto p = make_partials(own, T, 5632u, S);
            std::vector<u16> got(size_t(T) * 5632u), ref(got.size());
            SharedCost sc;
            check(shared_reduce(own, T, 5632u, S, p, got.data(), &sc) == kOk,
                  "shared_reduce ok");
            ref_shared_order(own, T, 5632u, S, p, ref.data());
            for (size_t i = 0u; i < got.size(); ++i) sweep_diffs += got[i] != ref[i];
            check(sc.rank_partial_read_bytes == u64(3u) * T * 5632u * 4u,
                  "rank partial read bytes");
            check(sc.split_partial_write_bytes == (S > 1u ? u64(3u) * S * T * 5632u * 4u : 0u),
                  "split write bytes");
            sweep_cases++;
        }
    }
    check(sweep_diffs == 0u, "T/S sweep tree+ascending exact");
    std::printf("SWEEP_TS cases=%llu diffs=%llu\n", (unsigned long long)sweep_cases,
                (unsigned long long)sweep_diffs);

    // Split-tree cancellation witness S=4 and S=8.
    const float eps = 1.0f / 33554432.0f;  // 2^-25, BF16 exact
    for (u32 S : {4u, 8u}) {
        const u32 N = 5632u;
        std::vector<std::vector<float>> p(3u, std::vector<float>(S * N, 0.0f));
        p[0][0u * N] = 1.0f;
        p[0][1u * N] = eps;
        p[0][2u * N] = -1.0f;
        p[0][3u * N] = eps;
        std::vector<u16> out(N);
        check(shared_reduce(own, 1u, N, S, p, out.data()) == kOk, "S witness ok");
        // mut=0 pinned tree; sequential mutant via d175 reduce_splits directly.
        std::vector<float> seq(S * N, 0.0f);
        for (u32 s = 0u; s < S; ++s) seq[size_t(s) * N] = p[0][size_t(s) * N];
        std::vector<float> seq_out(N);
        d175::reduce_splits(seq.data(), 1u, N, S, seq_out.data(), d175::kMutSeqSplit);
        check(out[0] == 0x0000u, "S tree cancellation -> +0");
        check(fb(seq_out[0]) == fb(eps) &&
                  d175::bf16_from_f32_rne(seq_out[0]) == 0x3300u,
              "S sequential witness -> 2^-25");
        std::printf("WITNESS split S=%u pinned=%04x seq=%04x (eps_f32=%08x)\n", S,
                    out[0], d175::bf16_from_f32_rne(seq_out[0]), fb(eps));
    }
    // Rank rotation cancellation witness (R=3): p=[1, eps, -1].
    {
        std::vector<float> p0(1u, 1.0f), p1(1u, eps), p2(1u, -1.0f);
        std::vector<const float*> ptrs = {p0.data(), p1.data(), p2.data()};
        std::vector<u16> asc(1u), rot(1u);
        check(d175::reduce_ranks(ptrs, 1u, 1u, asc.data(), 0u) == d175::kErrNone,
              "rank asc ok");
        check(d175::reduce_ranks(ptrs, 1u, 1u, rot.data(), d175::kMutRankRotate) ==
                  d175::kErrNone,
              "rank rot ok");
        check(asc[0] == 0x0000u && rot[0] == 0x3300u,
              "rank rotation witness differs");
        std::printf("WITNESS rank asc=%04x rot=%04x\n", asc[0], rot[0]);
    }

    // ---------------- 3. small full shared model + combine -----------------
    {
        const u32 D = 64u, N = 96u, K = 768u;
        const std::vector<u32> lens = {256u, 256u, 256u};
        const d175::SharedShards sh = d175::make_shards(N, lens);

        // w1 row major [K][D]; w2 [N][K].  Zero one 32-row block per rank
        // shard so the gated path has real skipped blocks.
        std::vector<u16> w1(size_t(K) * D), w2(size_t(N) * K);
        fill_rand_bf16(w1, -4, 1);
        fill_rand_bf16(w2, -6, 1);
        for (u32 r = 0u; r < 3u; ++r)
            for (u32 k = 0u; k < 32u; ++k)
                for (u32 d = 0u; d < D; ++d)
                    w1[size_t(sh.k0[r] + k) * D + d] = 0u;
        d175::SharedExpertModel m = d175::make_shared_model(D, N, w1, w2, sh);
        Ownership sm = Ownership::from_shards(15u, N, lens, K);  // combine over hidden N=96
        check(sm.hidden == N && sm.row_own.count[0] == 32u &&
                  sm.row_own.count[1] == 32u && sm.row_own.count[2] == 32u,
              "small rows 32/32/32");
        const float wl[3] = {0.0f, 1.5f, -2.0f};
        const float rl[3] = {-0.5f, 2.0f, 20.0f};
        const float max_forget = 0.1f;
        u64 small_cases = 0u, small_skipped = 0u, small_dense = 0u, small_sparse = 0u;
        for (u32 T : Ts) {
            std::vector<u16> post(size_t(T) * D);
            fill_rand_bf16(post, -4, 1);
            std::vector<u16> routed_full(size_t(T) * N);
            fill_rand_bf16(routed_full, -3, 1);
            std::vector<u16> streams(size_t(T) * 3u * N);
            fill_rand_bf16(streams, -3, 1);
            for (u32 S : Ss) {
                std::vector<u16> shared_d(size_t(T) * N), shared_g(size_t(T) * N);
                d175::JoinStats js_d, js_g;
                check(d175::run_shared_expert_from_post_write(
                          m, post.data(), T, S, true, 33u, 0u, shared_d.data(), js_d) ==
                          d175::kErrNone,
                      "small shared dense");
                check(d175::run_shared_expert_from_post_write(
                          m, post.data(), T, S, false, 25u, 0u, shared_g.data(), js_g) ==
                          d175::kErrNone,
                      "small shared gated");
                u64 diffs = 0u;
                for (size_t i = 0u; i < shared_d.size(); ++i)
                    diffs += shared_d[i] != shared_g[i];
                check(diffs == 0u, "small dense vs gated exact");
                u64 skipped = 0u, dense_b = 0u, sparse_b = 0u;
                for (auto& st : js_g.ranks) {
                    skipped += st.skipped_blocks;
                    dense_b += st.dense_blocks;
                    sparse_b += st.sparse_blocks;
                }
                check(skipped > 0u, "small gated exercises skipped blocks");
                small_skipped += skipped;
                small_dense += dense_b;
                small_sparse += sparse_b;
                for (bool ru : {true, false}) {
                    std::vector<u16> ref_g(streams.size()), dist_g(streams.size());
                    global_combine_ref(sm, T, 3u, streams.data(), shared_d.data(),
                                       routed_full.data(), ru, wl, rl, max_forget,
                                       ref_g.data());
                    u64 up = distributed_combine(sm, T, 3u, streams, shared_d.data(),
                                                 routed_full.data(), ru, wl, rl,
                                                 max_forget, dist_g);
                    check(up == u64(T) * N, "small updates sum");
                    for (size_t i = 0u; i < ref_g.size(); ++i)
                        check(ref_g[i] == dist_g[i], "small combine reconstruct exact");
                    small_cases++;
                }
                if (S == 4u && T == 4u)
                    std::printf("SMALL T=%u S=%u skipped_blocks=%llu dense=%llu sparse=%llu diffs=%llu\n",
                                T, S, (unsigned long long)skipped,
                                (unsigned long long)dense_b, (unsigned long long)sparse_b,
                                (unsigned long long)diffs);
            }
        }
        check(small_cases == 32u, "small case count");
        check(small_dense > 0u && small_sparse > 0u && small_skipped > 0u,
              "small modes dense+sparse+skip all exercised");
        std::printf("SMALL_MODES dense_blocks=%llu sparse_blocks=%llu skipped_blocks=%llu\n",
                    (unsigned long long)small_dense,
                    (unsigned long long)small_sparse,
                    (unsigned long long)small_skipped);
    }

    // ---------------- 4. production T/S + uneven routes --------------------
    {
        const u32 N = 5632u, streams = 3u;
        const float wl[3] = {0.25f, 1.75f, 3.0f};
        const float rl[3] = {-1.0f, 0.5f, 4.0f};
        const float max_forget = 0.1f;
        u64 prod_cases = 0u;
        for (u32 T : Ts) {
            // Build route table: top10, deliberately uneven.
            std::vector<u32> routes(size_t(T) * 10u);
            for (u32 t = 0u; t < T; ++t) {
                for (u32 k = 0u; k < 10u; ++k) {
                    if (t % 4u == 0u) routes[size_t(t) * 10 + k] = k;             // all rank0
                    else if (t % 4u == 1u) routes[size_t(t) * 10 + k] = 342u + k; // all rank2
                    else if (t % 4u == 2u) routes[size_t(t) * 10 + k] = (k % 3u == 0u ? 0u : k % 3u == 1u ? 171u : 342u) + k; // mixed
                    else routes[size_t(t) * 10 + k] = (k < 8u) ? (k * 41u) % 512u : 0xFFFFFFFFu; // padding
                }
            }
            // Per-expert latent outputs (10 slots), weighted; per-rank partial
            // accumulators -> ascending rank latent -> routed up_proj rows.
            const u32 Ldim = 1536u;
            std::vector<std::vector<std::vector<float>>> rank_lat(3u,
                std::vector<std::vector<float>>(T, std::vector<float>(Ldim, 0.0f)));
            std::vector<u32> local_sel(3u, 0u);
            for (u32 t = 0u; t < T; ++t) {
                for (u32 k = 0u; k < 10u; ++k) {
                    const u32 eid = routes[size_t(t) * 10 + k];
                    if (eid == 0xFFFFFFFFu) continue;
                    const u32 r = own.expert_owner(eid);
                    local_sel[r]++;
                    const float w = bf(b16(0.25f + float((eid * 7u + k) % 5u) * 0.125f));
                    for (u32 l = 0u; l < Ldim; ++l) {
                        const float ex = bf(b16(rnd_bf_val(-5, 0)));
                        const float term = d175::f32_mul(w, ex);
                        if (k == 0u) rank_lat[r][t][l] = term;
                        else rank_lat[r][t][l] = d175::f32_add(rank_lat[r][t][l], term);
                    }
                }
            }
            // Cast rank latent partial to BF16 before allreduce? D187 contract:
            // keep f32 partial, ascending rank f32 sum, then norm/up_proj BF16.
            std::vector<u16> routed_full(size_t(T) * N);
            for (u32 t = 0u; t < T; ++t) {
                std::vector<float> lat(Ldim);
                for (u32 l = 0u; l < Ldim; ++l) {
                    float a = rank_lat[0][t][l];
                    a = d175::f32_add(a, rank_lat[1][t][l]);
                    a = d175::f32_add(a, rank_lat[2][t][l]);
                    lat[l] = a;
                }
                for (u32 n = 0u; n < N; ++n) {
                    const float c = bf(b16(0.5f + float((n * 13u) % 9u) * 0.0625f));
                    const float v = d175::f32_mul(lat[n % Ldim], c);
                    routed_full[size_t(t) * N + n] = d175::bf16_from_f32_rne(v);
                }
            }
            std::vector<u16> stream_data(size_t(T) * streams * N);
            fill_rand_bf16(stream_data, -4, 1);
            for (u32 S : Ss) {
                auto p = make_partials(own, T, N, S);
                // Inject cross-rank cancellation at element 0 of token 0.
                for (u32 s = 0u; s < S; ++s) {
                    p[0][size_t(s) * T * N] = (s == 0u) ? 1.0f : 0.0f;
                    p[1][size_t(s) * T * N] = (s == 0u) ? eps : 0.0f;
                    p[2][size_t(s) * T * N] = (s == 0u) ? -1.0f : 0.0f;
                }
                std::vector<u16> shared_out(size_t(T) * N), ref_shared(shared_out.size());
                SharedCost sc;
                check(shared_reduce(own, T, N, S, p, shared_out.data(), &sc) == kOk,
                      "prod shared ok");
                ref_shared_order(own, T, N, S, p, ref_shared.data());
                for (size_t i = 0u; i < shared_out.size(); ++i)
                    check(shared_out[i] == ref_shared[i], "prod shared sweep exact");
                check(shared_out[0] == 0x0000u, "prod cancellation pinned at row0");
                for (bool ru : {true, false}) {
                    std::vector<u16> ref_g(stream_data.size()), dist_g(stream_data.size());
                    std::vector<std::vector<u16>> rsl;
                    global_combine_ref(own, T, streams, stream_data.data(), shared_out.data(),
                                       routed_full.data(), ru, wl, rl, max_forget,
                                       ref_g.data());
                    u64 up = distributed_combine(own, T, streams, stream_data, shared_out.data(),
                                                 routed_full.data(), ru, wl, rl,
                                                 max_forget, dist_g, &rsl);
                    check(up == u64(T) * N, "prod updates total");
                    check(rsl.size() == 3u && rsl[0].size() == size_t(T) * 1878u &&
                              rsl[1].size() == size_t(T) * 1877u &&
                              rsl[2].size() == size_t(T) * 1877u,
                          "prod routed slice shapes");
                    for (size_t i = 0u; i < ref_g.size(); ++i)
                        check(ref_g[i] == dist_g[i], "prod distributed == global");
                    prod_cases++;
                }
                if (T == 8u && S == 4u)
                    std::printf("PROD T=8 S=4 local_sel=%u/%u/%u shared0=%04x cases=%llu\n",
                                local_sel[0], local_sel[1], local_sel[2], shared_out[0],
                                (unsigned long long)prod_cases);
            }
        }
        check(prod_cases == 32u, "prod case count");
    }

    // ---------------- 5. sign-sensitive combine witnesses ------------------
    {
        const u32 N = 5632u, streams = 3u;
        std::vector<u16> streams_glob(size_t(streams) * N, 0u);
        std::vector<u16> shared(size_t(N), 0u), routed(size_t(N), 0u);
        // Find first BF16 pair/logit where f32 add before FMA differs from
        // BF16 pre-add (mutant).
        u16 pre_pin = 0u, pre_mut = 0u;
        bool found_pre = false;
        const u16 avals[] = {b16(1.0f), b16(1.5f), b16(2.0f), b16(-3.0f)};
        const u16 bvals[] = {b16(0.00390625f), b16(0.001953125f), b16(-0.0078125f),
                             b16(0.0234375f)};
        const float logits[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 5.0f, 20.0f};
        for (float lg : logits) {
            for (u16 a : avals) {
                for (u16 b : bvals) {
                    std::fill(streams_glob.begin(), streams_glob.end(), 0u);
                    for (u32 i = 0u; i < N; ++i) {
                        shared[i] = a;
                        routed[i] = b;
                    }
                    float wlt[3] = {lg, lg, lg}, rlt[3] = {-20.0f, -20.0f, -20.0f};
                    std::vector<u16> out_pin(size_t(streams) * N), out_ref(size_t(streams) * N);
                    BranchView sv = make_shared_view(own, shared.data(), 1u);
                    BranchView rv = make_routed_view(own, 0u, routed.data(), 1u);
                    // concentrate witness in row0 of rank0
                    check(combine_rank_fused(own, 0u, 1u, streams, streams_glob.data(),
                                             sv, rv, true, wlt, rlt, 0.1f,
                                             out_pin.data()) == kOk,
                          "pre witness combine");
                    // Mutant: BF16 pre-add then single-update wide write (local rows).
                    std::vector<u16> up_bf(size_t(own.row_own.count[0]));
                    std::vector<u16> sloc(out_pin.size());
                    for (u32 i = 0u; i < own.row_own.count[0]; ++i)
                        up_bf[i] = d175::bf16_from_f32_rne(
                            d175::f32_add(bf(shared[i]), bf(routed[i])));
                    // Build local streams slice for rank0 to compare row0.
                    std::vector<u16> stloc(size_t(streams) * own.row_own.count[0], 0u);
                    d175::wide_write_fused(stloc.data(), up_bf.data(), nullptr, wlt, rlt,
                                           1u, own.row_own.count[0], streams, 0.1f,
                                           sloc.data());
                    if (out_pin[0] != sloc[0]) {
                        found_pre = true;
                        pre_pin = out_pin[0];
                        pre_mut = sloc[0];
                        std::printf("WITNESS preadd a=%04x b=%04x logit=%g pin=%04x preadd=%04x\n",
                                    a, b, lg, pre_pin, pre_mut);
                        goto done_pre;
                    }
                }
            }
        }
    done_pre:
        check(found_pre, "BF16 pre-add witness found (bits differ)");
        check(pre_pin != pre_mut, "preadd witness differs");

        // Signed-zero skipped-routed witness: shared=-0, routed=+0, x=-0 ->
        // two-branch add canonicalizes up to +0; dropping extra flips to -0.
        {
            const u32 nr = own.row_own.count[0];
            std::vector<u16> st(size_t(streams) * N, 0x8000u);  // x = -0 all rows
            std::vector<u16> sh(size_t(N), 0x8000u), ro(size_t(N), 0x0000u);
            const float wl0[3] = {0.0f, 0.0f, 0.0f};
            const float rl0[3] = {100.0f, 100.0f, 100.0f};
            std::vector<u16> out_pin(size_t(streams) * nr), out_noextra(size_t(streams) * nr);
            std::vector<u16> stloc(size_t(streams) * nr, 0x8000u), shloc(nr, 0x8000u);
            BranchView sv = make_shared_view(own, sh.data(), 1u);
            BranchView rv = make_routed_view(own, 0u, ro.data(), 1u);
            check(combine_rank_fused(own, 0u, 1u, streams, st.data(),
                                     sv, rv, true, wl0, rl0, 0.1f,
                                     out_pin.data()) == kOk,
                  "zero witness combine");
            d175::wide_write_fused(stloc.data(), shloc.data(), nullptr, wl0, rl0,
                                   1u, nr, streams, 0.1f, out_noextra.data());
            // write=1.0, retention ~1.0: [-0 * 1 + (-0)] = +0 pinned vs -0 mutant.
            check(out_pin[0] == 0x0000u, "pinned -0 shared + +0 routed -> +0 stream");
            check(out_noextra[0] == 0x8000u, "skip-extra mutant -> -0 stream");
            check(out_pin[0] != out_noextra[0], "signed-zero distinguishes skip-extra");
            // reverse: shared=+0 routed=-0 -> +0 too
            std::vector<u16> sh2(size_t(N), 0x0000u), ro2(size_t(N), 0x8000u);
            BranchView sv2 = make_shared_view(own, sh2.data(), 1u);
            BranchView rv2 = make_routed_view(own, 0u, ro2.data(), 1u);
            std::vector<u16> out2(out_pin.size());
            check(combine_rank_fused(own, 0u, 1u, streams, st.data(),
                                     sv2, rv2, true, wl0, rl0, 0.1f,
                                     out2.data()) == kOk,
                  "zero witness reverse");
            check(out2[0] == 0x0000u, "pinned +0 shared + -0 routed -> +0");
            std::printf("WITNESS zero pin=%04x noextra=%04x reverse=%04x\n",
                        out_pin[0], out_noextra[0], out2[0]);
        }
    }

    // ---------------- 6. misplaced shared negative controls ----------------
    {
        const u32 T = 2u, nr = own.row_own.count[1], r0 = own.row_own.begin[1];
        std::vector<u16> shared(size_t(T) * own.hidden), routed(size_t(T) * nr);
        std::vector<u16> streams(size_t(T) * 3u * own.hidden);
        fill_rand_bf16(shared, -3, 1);
        fill_rand_bf16(routed, -3, 1);
        fill_rand_bf16(streams, -3, 0);
        const float wl[3] = {0.0f, 1.0f, 2.0f}, rl[3] = {0.0f, 0.0f, 0.0f};
        BranchView sv = make_shared_view(own, shared.data(), T);
        BranchView rv = make_routed_view(own, 1u, routed.data(), T);
        BranchView sv_row = sv; sv_row.row_offset = r0;
        BranchView sv_cut = sv; sv_cut.rows = nr;
        BranchView sv_par = sv; sv_par.reduced = false; sv_par.rank_mask = 1u << 1u;
        BranchView sv_str = sv; sv_str.token_stride = own.hidden - 1u;
        BranchView sv_alias = sv; sv_alias.data = routed.data() + nr;  // inside routed slice
        BranchView sv_swap; sv_swap = sv; sv_swap.kind = kRoutedBranch;
        BranchView rv_badrank = rv; rv_badrank.rank = 0u;
        BranchView rv_badrows = rv; rv_badrows.rows = nr - 1u;
        check(validate_pair_placement(own, 1u, T, own.hidden, sv, rv) == kOk,
              "valid placement accepted");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv_row, rv) &
                  kMisplacedShared,
              "shared row_offset=routed start rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv_cut, rv) &
                  kMisplacedShared,
              "shared width=routed slice rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv_par, rv) &
                  (kMisplacedShared | kShard),
              "shared unreduced rank partial rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv_str, rv) & kToken,
              "shared token stride rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv_alias, rv) &
                  kMisplacedShared,
              "shared pointer aliasing routed slice rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv_swap, rv) &
                  kMisplacedShared,
              "shared kind swapped rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv, rv_badrank) & kRank,
              "routed wrong rank rejected");
        check(validate_pair_placement(own, 1u, T, own.hidden, sv, rv_badrows) &
                  kRowOwn,
              "routed wrong rows rejected");
        // combine must fail closed and leave output untouched.
        std::vector<u16> out(streams.size(), 0xA5A5u);
        u32 e = combine_rank_fused(own, 1u, T, 3u, streams.data(), sv_row, rv, true,
                                   wl, rl, 0.1f, out.data());
        check((e & kMisplacedShared) != 0u, "combine rejects misplaced shared");
        bool untouched = true;
        for (u16 x : out) untouched &= x == 0xA5A5u;
        check(untouched, "rejected combine leaves output untouched");
        // Compare values: wrong shared slice vs valid differs.
        std::vector<u16> good(out.size()), bad(out.size());
        check(combine_rank_fused(own, 1u, T, 3u, streams.data(), sv, rv, true, wl,
                                 rl, 0.1f, good.data()) == kOk,
              "valid combine ok");
        std::vector<u16> shared_shifted(size_t(T) * own.hidden);
        for (u32 t = 0u; t < T; ++t)
            for (u32 n = 0u; n < own.hidden; ++n)
                shared_shifted[size_t(t) * own.hidden + n] =
                    shared[size_t(t) * own.hidden + ((n + 1u) % own.hidden)];
        BranchView sv_shift = make_shared_view(own, shared_shifted.data(), T);
        check(combine_rank_fused(own, 1u, T, 3u, streams.data(), sv_shift, rv, true,
                                 wl, rl, 0.1f, bad.data()) == kOk,
              "shifted shared combine ok");
        check(good != bad, "misplaced token/row shared value differs");
        std::printf("MISPLACED controls=8 rejected=8 fail_closed=1\n");
    }

    // ---------------- 7. coexist skipped routed groups ---------------------
    {
        const u32 T = 8u, streams = 3u, N = 5632u;
        CoexistPlan plan;
        plan.T = T;
        plan.topk = 10u;
        plan.groups = 224u;
        plan.ids.resize(size_t(T) * 10u);
        plan.skips.resize(size_t(T) * 10u);
        for (u32 t = 0u; t < T; ++t)
            for (u32 k = 0u; k < 10u; ++k) {
                const size_t z = size_t(t) * 10u + k;
                if (t == 0u) plan.ids[z] = k;            // all rank0
                else if (t == 1u) plan.ids[z] = 342u + k; // all rank2
                else plan.ids[z] = (k * 47u + t * 13u) % 512u;
                if (t == 7u && k >= 8u) plan.ids[z] = 0xFFFFFFFFu;  // padding
            }
        CoexistCounts none = coexist_counts(own, plan, streams);
        for (auto& sk : plan.skips) {
            sk.w[0] = sk.w[1] = sk.w[2] = ~0ull;
            sk.w[3] = 0xFFFFFFFFull;  // 224 valid bits
        }
        CoexistCounts all = coexist_counts(own, plan, streams);
        check(all.routed_selected == none.routed_selected &&
                  all.routed_padding == none.routed_padding &&
                  all.routed_groups_total == none.routed_groups_total,
              "coexist skip-independent route totals");
        check(all.routed_selected == 78u && all.routed_padding == 2u,
              "coexist selected/padding count");
        check(all.routed_groups_total == 78u * 224u, "routed groups total");
        check(all.routed_groups_skipped == 78u * 224u, "routed groups all skipped");
        check(all.shared_partials_required == u64(3u) * T * N, "shared partials required");
        check(all.shared_group_row_terms == u64(T) * N * 224u, "shared group-row terms");
        check(all.shared_stream_updates == u64(T) * N * streams, "shared stream updates");
        check(all.shared_partials_required == none.shared_partials_required &&
                  all.shared_group_row_terms == none.shared_group_row_terms &&
                  all.shared_stream_updates == none.shared_stream_updates,
              "shared coexists with all routed skips");
        check(all.zero_routed_tokens[1] >= 1u && all.zero_routed_tokens[2] >= 1u,
              "tokens with zero local routed experts on a rank");
        for (u32 r = 0u; r < own.ranks; ++r) {
            const u64 per_tok_group_row = u64(own.shared_glen[r]) * N;
            const u64 per_tok_stream_rows = u64(own.row_own.count[r]) * streams;
            std::printf("COEXIST_RANK r=%u sharedK=%u blocks=%u per_tok_group_rows=%llu "
                        "owned_rows=%u per_tok_stream_rows=%llu all_224_shared_groups_survive=1\n",
                        r, own.shared_klen[r], own.shared_glen[r],
                        (unsigned long long)per_tok_group_row, own.row_own.count[r],
                        (unsigned long long)per_tok_stream_rows);
        }
        std::printf("COEXIST routed_sel=%llu pad=%llu rg=%llu skip=%llu "
                    "shared_partials=%llu group_rows=%llu stream_upd=%llu zero_tok=%llu/%llu/%llu\n",
                    (unsigned long long)all.routed_selected,
                    (unsigned long long)all.routed_padding,
                    (unsigned long long)all.routed_groups_total,
                    (unsigned long long)all.routed_groups_skipped,
                    (unsigned long long)all.shared_partials_required,
                    (unsigned long long)all.shared_group_row_terms,
                    (unsigned long long)all.shared_stream_updates,
                    (unsigned long long)all.zero_routed_tokens[0],
                    (unsigned long long)all.zero_routed_tokens[1],
                    (unsigned long long)all.zero_routed_tokens[2]);

        // Value: all routed skipped -> rendered routed slices are zero; shared
        // still present on every token/row/stream.  Skipping shared or rank2's
        // shared partial changes output.
        auto p = make_partials(own, T, N, 4u);
        std::vector<u16> shared_out(size_t(T) * N);
        check(shared_reduce(own, T, N, 4u, p, shared_out.data()) == kOk,
              "coexist shared reduce");
        std::vector<u16> stream_data(size_t(T) * streams * N, 0u);
        const float wl[3] = {20.0f, 20.0f, 20.0f};
        const float rl[3] = {100.0f, 100.0f, 100.0f};
        std::vector<u16> routed_full(size_t(T) * N, 0u);
        // Fix any -0 shared to nonzero so omission count is unambiguous; keep
        // one row as -0 separately below.
        u64 nonzero_rows = 0u;
        for (u32 t = 0u; t < T; ++t)
            for (u32 n = 0u; n < N; ++n) {
                u16& x = shared_out[size_t(t) * N + n];
                if (x == 0u || x == 0x8000u) x = b16(0.5f + float((t + n) % 7u) * 0.125f);
                nonzero_rows++;
            }
        std::vector<u16> out_full(stream_data.size()), out_zero(stream_data.size());
        u64 up = distributed_combine(own, T, streams, stream_data, shared_out.data(),
                                     routed_full.data(), true, wl, rl, 0.1f,
                                     out_full);
        check(up == u64(T) * N, "coexist combine all rows");
        std::vector<u16> zero_shared(size_t(T) * N, 0u);
        distributed_combine(own, T, streams, stream_data, zero_shared.data(),
                            routed_full.data(), true, wl, rl, 0.1f, out_zero);
        u64 diff_stream = 0u, diff_rows = 0u;
        for (u32 t = 0u; t < T; ++t)
            for (u32 n = 0u; n < N; ++n) {
                bool any = false;
                for (u32 s = 0u; s < streams; ++s) {
                    const size_t i = (size_t(t) * streams + s) * N + n;
                    diff_stream += out_full[i] != out_zero[i];
                    any |= out_full[i] != out_zero[i];
                }
                diff_rows += any;
            }
        check(diff_rows == nonzero_rows, "every token-row keeps shared contribution");
        check(diff_stream == u64(T) * N * streams, "every token-row-stream keeps shared");
        // Drop rank2's shared rank partial -> changes shared rows.
        auto p_no2 = p;
        std::fill(p_no2[2].begin(), p_no2[2].end(), 0.0f);
        std::vector<u16> shared_no2(size_t(T) * N);
        check(shared_reduce(own, T, N, 4u, p_no2, shared_no2.data()) == kOk,
              "no-rank2 reduce ok");
        u64 rank2_diffs = 0u;
        for (size_t i = 0u; i < shared_no2.size(); ++i)
            rank2_diffs += shared_no2[i] != shared_out[i];
        check(rank2_diffs > size_t(T) * N * 9u / 10u,
              "rank2 shared partial required even with zero routed experts");
        std::printf("COEXIST_VALUE rows=%llu stream_diffs=%llu no_rank2_diffs=%llu\n",
                    (unsigned long long)diff_rows,
                    (unsigned long long)diff_stream,
                    (unsigned long long)rank2_diffs);
    }

    // ---------------- 8. MXFP4/BF16 + timed vs synthetic -------------------
    {
        const u64 routed_groups_layer = u64(512u) * 224u;  // 512 whole experts * 224
        check(routed_groups_layer == 114688u, "routed MXFP4 group count");
        check(own.shared_groups_total() == 224u && own.shared_glen[0] == 76u &&
                  own.shared_glen[1] == 76u && own.shared_glen[2] == 72u,
              "shared BF16 group count 76+76+72=224");
        const u64 rec_bytes = u64(1536u) * 3584u + u64(1536u) * 224u;  // W2 16B/group +1B scale
        check(rec_bytes == 5849088u, "one native routed W2 expert bytes");
        std::printf("SEPARATE routed_mxfp4_experts=512 groups=512x224=%llu expert_w2_bytes=%llu "
                    "shared_bf16_ranks=3 blocks=76/76/72=224\n",
                    (unsigned long long)routed_groups_layer,
                    (unsigned long long)rec_bytes);

        // Parse gfx1151 BF16 W2 timed log (S=16 fixed, N=5632) separately.
        std::ifstream bf(bench_path);
        check(bf.good(), "bench file opens");
        std::string line, header;
        struct Point { std::map<std::string, std::string> kv; };
        std::vector<Point> pts;
        u32 point_lines = 0u;
        while (std::getline(bf, line)) {
            if (line.rfind("BENCH_DEVICE", 0) == 0) header = line;
            if (line.rfind("POINT ", 0) != 0) continue;
            point_lines++;
            Point p;
            size_t i = 6u;
            while (i < line.size()) {
                while (i < line.size() && line[i] == ' ') ++i;
                size_t j = i;
                while (j < line.size() && line[j] != ' ') ++j;
                std::string tok = line.substr(i, j - i);
                size_t eq = tok.find('=');
                if (eq != std::string::npos)
                    p.kv[tok.substr(0, eq)] = tok.substr(eq + 1u);
                i = j;
            }
            pts.push_back(p);
        }
        check(header.find("arch=gfx1151") != std::string::npos &&
                  header.find("N=5632") != std::string::npos &&
                  header.find("splits=16") != std::string::npos,
              "bench header gfx1151 N5632 splits16");
        check(point_lines == 48u, "bench POINT count 48");
        auto find_point = [&](const char* K, const char* T, const char* s,
                              const char* rho) -> const Point* {
            for (const auto& p : pts) {
                auto g = [&](const char* key) {
                    auto it = p.kv.find(key);
                    return it == p.kv.end() ? std::string() : it->second;
                };
                if (g("K") == K && g("T") == T && g("s") == s && g("rho") == rho)
                    return &p;
            }
            return nullptr;
        };
        const Point* q1 = find_point("2432", "1", "0.90", "0.85");
        const Point* q4 = find_point("2432", "4", "0.90", "0.85");
        check(q1 != nullptr && q4 != nullptr, "bench K2432 T1/T4 s.90 rho.85 present");
        check(q1->kv.at("verdict") == "PASS" && q4->kv.at("verdict") == "PASS",
              "bench selected verdict PASS");
        check(q1->kv.at("dense_mean") == "0.139837" &&
                  q1->kv.at("gated_mean") == "0.058212" &&
                  q1->kv.at("dense_bytes") == "27394048" &&
                  q1->kv.at("gated_bytes") == "2861056",
              "bench K2432 T1 timed values");
        check(q4->kv.at("dense_mean") == "0.158039" &&
                  q4->kv.at("gated_mean") == "0.083251" &&
                  q4->kv.at("gated_bytes") == "3908608",
              "bench K2432 T4 timed values");
        std::printf("TIMED_GFX1151_BF16 S=16 N=5632 K=2432 T=1 dense_mean_ms=%s "
                    "gated_mean_ms=%s (s=.90 rho=.85) T=4 dense_mean_ms=%s gated_mean_ms=%s "
                    "rank2_K=2304=UNKNOWN\n",
                    q1->kv.at("dense_mean").c_str(), q1->kv.at("gated_mean").c_str(),
                    q4->kv.at("dense_mean").c_str(), q4->kv.at("gated_mean").c_str());
        const u64 shared_dense_bytes_3rank_known = u64(2u) * 27394048u;
        std::printf("TIMED_SHARED_W2 2xK2432_dense_bytes=%llu rank2_K2304_bytes=UNKNOWN\n",
                    (unsigned long long)shared_dense_bytes_3rank_known);
    }

    // ---------------- 9. host synthetic timing (L3 only) -------------------
    {
        const u32 T = 8u, S = 4u, N = 5632u, streams = 3u;
        auto p = make_partials(own, T, N, S);
        std::vector<u16> shared_out(size_t(T) * N);
        check(shared_reduce(own, T, N, S, p, shared_out.data()) == kOk,
              "timing shared reduce");
        std::vector<u16> routed_full(size_t(T) * N), streams_g(size_t(T) * streams * N);
        fill_rand_bf16(routed_full, -4, 0);
        fill_rand_bf16(streams_g, -4, 0);
        const float wl[3] = {0.0f, 1.0f, 2.0f}, rl[3] = {0.0f, 0.0f, 0.0f};
        // Prepare valid rank slices once.
        std::vector<std::vector<u16>> rslices(3u);
        std::vector<BranchView> rviews;
        BranchView sv = make_shared_view(own, shared_out.data(), T);
        for (u32 r = 0u; r < 3u; ++r) {
            const u32 r0 = own.row_own.begin[r], nr = own.row_own.count[r];
            rslices[r].resize(size_t(T) * nr);
            for (u32 t = 0u; t < T; ++t)
                for (u32 i = 0u; i < nr; ++i)
                    rslices[r][size_t(t) * nr + i] = routed_full[size_t(t) * N + r0 + i];
            rviews.push_back(make_routed_view(own, r, rslices[r].data(), T));
        }
        std::vector<u16> out_loc;
        const u32 warm = 20u, reps = 100u;
        auto run_all = [&]() {
            for (u32 r = 0u; r < 3u; ++r) {
                const u32 nr = own.row_own.count[r];
                out_loc.resize(size_t(T) * streams * nr);
                u32 e = combine_rank_fused(own, r, T, streams, streams_g.data(), sv,
                                           rviews[r], true, wl, rl, 0.1f,
                                           out_loc.data());
                if (e != kOk) std::abort();
            }
        };
        auto t0 = std::chrono::steady_clock::now();
        for (u32 i = 0u; i < warm; ++i) run_all();
        auto t1 = std::chrono::steady_clock::now();
        for (u32 i = 0u; i < reps; ++i) run_all();
        auto t2 = std::chrono::steady_clock::now();
        const double warm_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double timed_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double incl_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
        // Unfused reference: build upd BF16 per local slice + wide write.
        auto run_unfused = [&]() {
            for (u32 r = 0u; r < 3u; ++r) {
                const u32 nr = own.row_own.count[r], r0 = own.row_own.begin[r];
                std::vector<u16> upd(size_t(T) * nr), stl(size_t(T) * streams * nr),
                    outl(size_t(T) * streams * nr);
                for (u32 t = 0u; t < T; ++t)
                    for (u32 i = 0u; i < nr; ++i) {
                        upd[size_t(t) * nr + i] = d175::bf16_from_f32_rne(d175::f32_add(
                            bf(shared_out[size_t(t) * N + r0 + i]),
                            bf(rslices[r][size_t(t) * nr + i])));
                        for (u32 s = 0u; s < streams; ++s)
                            stl[(size_t(t) * streams + s) * nr + i] =
                                streams_g[(size_t(t) * streams + s) * N + r0 + i];
                    }
                d175::wide_write_fused(stl.data(), upd.data(), nullptr, wl, rl, T, nr,
                                       streams, 0.1f, outl.data());
            }
        };
        auto u0 = std::chrono::steady_clock::now();
        for (u32 i = 0u; i < warm; ++i) run_unfused();
        for (u32 i = 0u; i < reps; ++i) run_unfused();
        auto u1 = std::chrono::steady_clock::now();
        const double unf_ms = std::chrono::duration<double, std::milli>(u1 - u0).count();
        LayerCost lc1 = layer_cost(own, T, S, true, streams);
        LayerCost lc4 = layer_cost(own, 4u, S, true, streams);
        std::printf("TIMED_HOST_SYNTH_L3 T=8 S=4 streams=3 warmups=%u reps=%u "
                    "folded_warm_ms=%.3f folded_timed_ms=%.3f folded_incl_ms=%.3f "
                    "unfused_incl_ms=%.3f ratio_incl=%.3f\n",
                    warm, reps, warm_ms, timed_ms, incl_ms, unf_ms, unf_ms / incl_ms);
        std::printf("COST T=8 S=4 sparse_shared: split_wr=%llu split_rd=%llu mask_rd=%llu "
                    "rank_rd=%llu shared_wr=%llu branch_rd=%llu stream_rd=%llu stream_wr=%llu "
                    "extra_launches=%u unfused_extra_B=%llu\n",
                    (unsigned long long)lc1.shared_split_partial_write_bytes,
                    (unsigned long long)lc1.shared_split_partial_read_bytes,
                    (unsigned long long)(lc1.shared_mask_build_read_bytes +
                                         lc1.shared_mask_compute_read_bytes),
                    (unsigned long long)lc1.shared_rank_partial_read_bytes,
                    (unsigned long long)lc1.shared_out_write_bytes,
                    (unsigned long long)lc1.combine_branch_load_bytes,
                    (unsigned long long)lc1.stream_read_bytes,
                    (unsigned long long)lc1.stream_write_bytes,
                    lc1.combine_extra_launches,
                    (unsigned long long)lc1.separate_combine_extra_bytes);
        (void)lc4;
    }

    std::printf("RESULT: %s checks=%ld failures=%ld\n", g_fail ? "FAIL" : "PASS",
                g_checks, g_fail);
    return g_fail ? 1 : 0;
}
