#include "../src/kernels.hpp"
#include "../src/tp3_model.hpp"
#include "../src/tp3_transport.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

using namespace hm::tp3;
using Clock = std::chrono::steady_clock;

static uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static bool bit_equal(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void fill_bf16(std::vector<uint16_t> &v, uint64_t seed, float scale) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t h = splitmix64(seed ^ (i * 0x9e3779b185ebca87ULL));
        const float u = float(int64_t(h & 0xffffu) - 32768) / 32768.0f;
        v[i] = hm::kernels::f32_to_bf16(u * scale);
    }
}

static void fill_norm_bf16(std::vector<uint16_t> &v, uint64_t seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t h = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        const float u = 0.75f + 0.5f * float(h & 0xffffu) / 65535.0f;
        v[i] = hm::kernels::f32_to_bf16(u);
    }
}

static RawLayerWeights make_synth_layer(const hm::d1::Config &cfg, hm::d1::LayerType type,
                                        uint64_t seed) {
    const int H = cfg.hidden, I = cfg.intermediate;
    const int HD = cfg.head_dim, NH = cfg.heads, NKV = cfg.kv_heads;
    const int KV = NKV * HD, L = cfg.conv_l_cache;
    RawLayerWeights lw;
    lw.type = type;
    lw.op_norm.resize(size_t(H));
    lw.post_op_norm.resize(size_t(H));
    lw.ffn_norm.resize(size_t(H));
    lw.post_ffn_norm.resize(size_t(H));
    fill_norm_bf16(lw.op_norm, seed + 1);
    fill_norm_bf16(lw.post_op_norm, seed + 2);
    fill_norm_bf16(lw.ffn_norm, seed + 3);
    fill_norm_bf16(lw.post_ffn_norm, seed + 4);

    const float wscale = 1.0f / std::sqrt(float(H));
    lw.w1.resize(size_t(I) * size_t(H));
    lw.w3.resize(size_t(I) * size_t(H));
    lw.w2.resize(size_t(H) * size_t(I));
    fill_bf16(lw.w1, seed + 10, wscale);
    fill_bf16(lw.w3, seed + 11, wscale);
    fill_bf16(lw.w2, seed + 12, 1.0f / std::sqrt(float(I)));

    if (type == hm::d1::LayerType::Conv) {
        lw.conv_in.resize(size_t(3 * H) * size_t(H));
        lw.conv_out.resize(size_t(H) * size_t(H));
        lw.conv_w.resize(size_t(H) * size_t(L));
        fill_bf16(lw.conv_in, seed + 20, wscale);
        fill_bf16(lw.conv_out, seed + 21, wscale);
        fill_bf16(lw.conv_w, seed + 22, 0.25f);
    } else {
        lw.q_proj.resize(size_t(H) * size_t(H));
        lw.k_proj.resize(size_t(KV) * size_t(H));
        lw.v_proj.resize(size_t(KV) * size_t(H));
        lw.o_proj.resize(size_t(H) * size_t(H));
        lw.gate_proj.resize(size_t(NH) * size_t(H));
        lw.q_norm.resize(size_t(HD));
        lw.k_norm.resize(size_t(HD));
        fill_bf16(lw.q_proj, seed + 30, wscale);
        fill_bf16(lw.k_proj, seed + 31, wscale);
        fill_bf16(lw.v_proj, seed + 32, wscale);
        fill_bf16(lw.o_proj, seed + 33, wscale);
        fill_bf16(lw.gate_proj, seed + 34, wscale);
        fill_norm_bf16(lw.q_norm, seed + 35);
        fill_norm_bf16(lw.k_norm, seed + 36);
    }
    return lw;
}

static hm::d1::Config make_mini_d1_config() {
    hm::d1::Config c = make_d1_2b_config();
    c.hidden = 64;
    c.intermediate = 240;
    c.vocab = 256;
    c.heads = 16;
    c.kv_heads = 4;
    c.head_dim = 4;
    c.sliding_window = 8;
    return c;
}

static RawModelWeights make_mini_d1_weights(const hm::d1::Config &cfg, uint64_t seed) {
    RawModelWeights rw;
    rw.embed.resize(size_t(cfg.vocab) * size_t(cfg.hidden));
    rw.embed_norm.resize(size_t(cfg.hidden));
    fill_bf16(rw.embed, seed + 100, 0.5f);
    fill_norm_bf16(rw.embed_norm, seed + 101);
    rw.banks.reserve(size_t(cfg.layers));
    for (int li = 0; li < cfg.layers; ++li) {
        rw.banks.push_back(
            make_synth_layer(cfg, cfg.layer_types[size_t(li)], seed + uint64_t(li + 1) * 1000u));
    }
    return rw;
}

static void test_d1_2b_shard_plan_and_impossibilities() {
    const hm::d1::Config cfg = make_d1_2b_config();
    Tp3Config tp{};
    tp.rank = 0;
    tp.transport_kind = Tp3TransportKind::RoceRdma;
    tp.exactness = Tp3ExactnessContract::StrictBaselineZeroUlp;
    tp.exec_mode = Tp3ExecutionMode::FullKColumnShardAllGather;
    tp.output_wire_dtype = Tp3WireDtype::Fp32;

    Tp3ShardPlan plan;
    std::string err;
    CHECK(validate_tp3_contract(cfg, tp, plan, err) == Tp3Status::Ok);

    // Exact d1-2B shard geometry.
    CHECK(plan.conv_shards[0] == 704 && plan.conv_shards[1] == 672 && plan.conv_shards[2] == 672);
    CHECK(plan.out_shards[0] == 704 && plan.out_shards[1] == 672 && plan.out_shards[2] == 672);
    CHECK(plan.ffn_shards[0] == 2560 && plan.ffn_shards[1] == 2560 && plan.ffn_shards[2] == 2560);
    CHECK(plan.q_heads[0] == 6 && plan.q_heads[1] == 5 && plan.q_heads[2] == 5);
    CHECK(plan.kv_head_start[0] == 0 && plan.kv_head_count[0] == 2);
    CHECK(plan.kv_head_start[1] == 1 && plan.kv_head_count[1] == 2);
    CHECK(plan.kv_head_start[2] == 2 && plan.kv_head_count[2] == 2);
    CHECK(plan.total_stages == 48u);

    // Exact N32 packed linear weight byte counts matching C1 roofline conservation.
    CHECK(plan.full_n32_linear_bytes == 2'933'260'288ULL);
    CHECK(plan.packed_n32_linear_bytes[0] == 1'003'618'304ULL);
    CHECK(plan.packed_n32_linear_bytes[1] == 977'797'120ULL);
    CHECK(plan.packed_n32_linear_bytes[2] == 977'797'120ULL);
    const size_t cluster = plan.packed_n32_linear_bytes[0] + plan.packed_n32_linear_bytes[1] +
                           plan.packed_n32_linear_bytes[2];
    CHECK(cluster == 2'959'212'544ULL);

    // Impossibility 1: split-K partial-sum reduction under StrictBaselineZeroUlp MUST be rejected.
    {
        Tp3Config bad = tp;
        bad.exec_mode = Tp3ExecutionMode::SplitKPartialSum;
        CHECK(validate_tp3_contract(cfg, bad, plan, err) == Tp3Status::ImpossibleSplitKZeroUlp);
    }
    // Impossibility 2: BF16 output wire truncation MUST be rejected.
    {
        Tp3Config bad = tp;
        bad.output_wire_dtype = Tp3WireDtype::Bf16;
        CHECK(validate_tp3_contract(cfg, bad, plan, err) == Tp3Status::LossyWireRejected);
    }
    // Impossibility 3: TCP fallback MUST be rejected.
    {
        Tp3Config bad = tp;
        bad.transport_kind = Tp3TransportKind::TcpForbidden;
        CHECK(validate_tp3_contract(cfg, bad, plan, err) == Tp3Status::ForbiddenTcpFallback);
    }
    // Impossibility 4: bad world size, rank, or non-summing shards MUST be rejected.
    {
        Tp3Config bad = tp;
        bad.world_size = 2;
        CHECK(validate_tp3_contract(cfg, bad, plan, err) == Tp3Status::InvalidArgument);
        bad = tp;
        bad.rank = 3;
        CHECK(validate_tp3_contract(cfg, bad, plan, err) == Tp3Status::InvalidArgument);
        bad = tp;
        bad.conv_shards[0] = 704;
        bad.conv_shards[1] = 672;
        bad.conv_shards[2] = 640; // sum 2016 != 2048
        CHECK(validate_tp3_contract(cfg, bad, plan, err) == Tp3Status::InvalidGeometry);
    }
    std::printf("  shard plan & impossibility detection: OK (48 stages, cluster=%zu B)\n", cluster);
}

static void test_splitk_impossibility_witness_vs_fullk_zero_ulp() {
    // Prove constructively on exact d1-2B K widths (conv_out 704/672/672, o_proj 768/640/640,
    // w2 2560/2560/2560) that split-K canonical FP32 ((p0+p1)+p2) reassociates vs single-node
    // baseline, whereas our full-K output-column shard (704/672/672) is 0-ULP bit-exact.
    struct Case {
        const char *name;
        int k;
        int ksplit[3];
        uint64_t seed;
    };
    const Case cases[] = {
        {"conv_out", 2048, {704, 672, 672}, 7001u},
        {"o_proj", 2048, {768, 640, 640}, 7002u},
        {"w2", 7680, {2560, 2560, 2560}, 7003u},
    };
    const int out_shards[3] = {704, 672, 672};
    const int m = 13, n = 2048;

    for (const auto &cs : cases) {
        std::vector<uint16_t> a(size_t(m) * size_t(cs.k));
        std::vector<uint16_t> w(size_t(n) * size_t(cs.k));
        fill_bf16(a, cs.seed, 0.25f);
        fill_bf16(w, cs.seed + 50, 0.25f);

        // Single-node full-K baseline (N=2048).
        std::vector<uint16_t> wp_full(hm::kernels::packed_bf16_elems(n, cs.k));
        hm::kernels::pack_bf16_n32k2(w.data(), wp_full.data(), n, cs.k);
        std::vector<float> base(size_t(m) * size_t(n));
        hm::kernels::matmul_bf16_packed(a.data(), wp_full.data(), base.data(), m, n, cs.k, 1);

        // 1) Split-K canonical FP32 ((p0+p1)+p2) over first 64 cols MUST diverge from baseline.
        const int n_check = 64;
        std::vector<float> p[3];
        int k0 = 0;
        for (int r = 0; r < 3; ++r) {
            const int kr = cs.ksplit[r];
            std::vector<uint16_t> a_sub(size_t(m) * size_t(kr));
            for (int row = 0; row < m; ++row)
                std::memcpy(a_sub.data() + size_t(row) * size_t(kr),
                            a.data() + size_t(row) * size_t(cs.k) + size_t(k0),
                            size_t(kr) * sizeof(uint16_t));
            std::vector<uint16_t> wp_k(hm::kernels::packed_bf16_elems(n_check, kr));
            hm::kernels::pack_bf16_kslice_n32k2(w.data(), wp_k.data(), n_check, cs.k, k0, kr);
            p[r].resize(size_t(m) * size_t(n_check));
            hm::kernels::matmul_bf16_packed(a_sub.data(), wp_k.data(), p[r].data(), m, n_check, kr,
                                            1);
            k0 += kr;
        }
        std::vector<float> split_canon(size_t(m) * size_t(n_check));
        reduce3_canonical_fp32_diagnostic(p[0].data(), p[1].data(), p[2].data(), split_canon.data(),
                                          split_canon.size());
        size_t diffs = 0;
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n_check; ++col) {
                if (f32_bits(split_canon[size_t(row) * size_t(n_check) + size_t(col)]) !=
                    f32_bits(base[size_t(row) * size_t(n) + size_t(col)])) {
                    ++diffs;
                }
            }
        }
        CHECK(diffs > 0); // Proves split-K FP32 cannot preserve 0 ULP vs baseline!

        // 2) Full-K output-column sharding (704/672/672) MUST be 0-ULP bit-exact on all 2048 cols!
        std::vector<float> gathered(size_t(m) * size_t(n), -99.0f);
        int n0 = 0;
        for (int r = 0; r < 3; ++r) {
            const int nr = out_shards[r];
            std::vector<uint16_t> wp_r(hm::kernels::packed_bf16_elems(nr, cs.k));
            hm::kernels::pack_bf16_n32k2(w.data() + size_t(n0) * size_t(cs.k), wp_r.data(), nr,
                                         cs.k);
            std::vector<float> part(size_t(m) * size_t(nr));
            hm::kernels::matmul_bf16_packed(a.data(), wp_r.data(), part.data(), m, nr, cs.k, 1);
            for (int row = 0; row < m; ++row) {
                std::memcpy(gathered.data() + size_t(row) * size_t(n) + size_t(n0),
                            part.data() + size_t(row) * size_t(nr), size_t(nr) * sizeof(float));
            }
            n0 += nr;
        }
        CHECK(bit_equal(gathered, base));
        std::printf("  %-8s K=%d: split-K diverged on %zu/%d elems; full-K col-shard (704/672/672) "
                    "0-ULP bit-exact on all %d elems\n",
                    cs.name, cs.k, diffs, m * n_check, m * n);
    }
}

static void run_3rank_forward(Tp3Model models[3], LocalCpuTp3Transport &fabric,
                              const std::vector<int> &ids, int state_len,
                              const std::vector<int> &question,
                              const std::vector<size_t> &answer_slots,
                              const std::vector<int> &option_ids, Clock::time_point deadline,
                              Tp3Status out_st[3], std::vector<float> out_logits[3],
                              int warm_cached_rows = 0) {
    std::string errs[3];
    std::thread threads[3];
    for (int r = 0; r < 3; ++r) {
        threads[r] = std::thread([&, r] {
            out_st[r] = models[r].forward_logits(ids, state_len, question, answer_slots, option_ids,
                                                 deadline, &fabric, out_logits[r], errs[r],
                                                 warm_cached_rows);
        });
    }
    for (auto &t : threads) t.join();
}

static void test_full_width_d1_2b_24layer_zero_ulp() {
    // Full d1-2B dimensions (H=2048, I=7680, NH=16, NKV=4, HD=128, 24 layers = 13C/5S/6F,
    // conv 704/672/672, FFN 2560, attn Q 6/5/5 + replicated KV {0,1}/{1,2}/{2,3}, 48 stages).
    // Uses 3 shared weight banks (Conv, Sliding, Full) so offline CPU RAM stays bounded (~270 MB).
    hm::d1::Config cfg = make_d1_2b_config();
    cfg.vocab = 64; // compact vocab for offline synthetic test (text tower dims are 100% real d1-2B)

    RawModelWeights raw;
    raw.embed.resize(size_t(cfg.vocab) * size_t(cfg.hidden));
    raw.embed_norm.resize(size_t(cfg.hidden));
    fill_bf16(raw.embed, 0xD12Bu, 0.5f);
    fill_norm_bf16(raw.embed_norm, 0xD12Cu);
    raw.banks.push_back(make_synth_layer(cfg, hm::d1::LayerType::Conv, 10000u));
    raw.banks.push_back(make_synth_layer(cfg, hm::d1::LayerType::Sliding, 20000u));
    raw.banks.push_back(make_synth_layer(cfg, hm::d1::LayerType::Full, 30000u));
    raw.layer_bank.resize(size_t(cfg.layers));
    for (int li = 0; li < cfg.layers; ++li) {
        if (cfg.layer_types[size_t(li)] == hm::d1::LayerType::Conv) raw.layer_bank[size_t(li)] = 0;
        else if (cfg.layer_types[size_t(li)] == hm::d1::LayerType::Sliding)
            raw.layer_bank[size_t(li)] = 1;
        else raw.layer_bank[size_t(li)] = 2;
    }

    SingleNodeReferenceModel ref_model;
    std::string err;
    CHECK(ref_model.load_from_memory(cfg, raw, 32, err) == Tp3Status::Ok);

    Tp3Model ranks[3];
    for (uint32_t r = 0; r < 3; ++r) {
        Tp3Config tc{};
        tc.rank = r;
        tc.threads = 1;
        tc.max_tokens = 32;
        tc.transport_kind = Tp3TransportKind::LocalCpuFabric;
        CHECK(ranks[r].load_from_memory(cfg, raw, tc, err) == Tp3Status::Ok);
        CHECK(ranks[r].shard_plan().conv_shards[r] == (r == 0 ? 704 : 672));
        CHECK(ranks[r].shard_plan().ffn_shards[r] == 2560);
        CHECK(ranks[r].shard_plan().q_heads[r] == (r == 0 ? 6 : 5));
        CHECK(ranks[r].shard_plan().kv_head_start[r] == int(r));
        CHECK(ranks[r].shard_plan().kv_head_count[r] == 2);
    }

    const std::vector<int> ids = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53};
    const int state_len = 10;
    const std::vector<int> question = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 2, 2};
    const std::vector<size_t> slots = {11, 13};
    const std::vector<int> opts = {2, 3, 4, 5};

    std::vector<float> ref_logits;
    CHECK(ref_model.forward_logits(ids, state_len, question, slots, opts, ref_logits, err) ==
          Tp3Status::Ok);

    LocalCpuTp3Transport fabric(128u);
    Tp3Status st[3]{};
    std::vector<float> tp_logits[3];
    run_3rank_forward(ranks, fabric, ids, state_len, question, slots, opts,
                      Clock::now() + std::chrono::seconds(30), st, tp_logits);
    for (int r = 0; r < 3; ++r) {
        CHECK(st[r] == Tp3Status::Ok);
        CHECK(bit_equal(tp_logits[r], ref_logits));
    }
    CHECK(fabric.distinct_stage_count() == 48u);
    const auto recs = fabric.recorded_exchanges();
    CHECK(recs.size() == 96u); // 48 Input-K BF16 + 48 Output-Col FP32 AllGathers

    // Null transport MUST fail closed with MissingTransport (no silent 1-node fallback!).
    {
        std::vector<float> sentinel(slots.size() * opts.size(), 987.65f);
        std::vector<float> untouched = sentinel;
        CHECK(ranks[0].forward_logits(ids, state_len, question, slots, opts,
                                      Clock::now() + std::chrono::seconds(5), nullptr, untouched,
                                      err) == Tp3Status::MissingTransport);
        CHECK(bit_equal(untouched, sentinel));
    }

    // 1-bit weight mutation negative control on rank 1 MUST break bit-exact parity.
    {
        RawModelWeights mut = raw;
        mut.banks[0].conv_out[size_t(704 + 13) * size_t(cfg.hidden) + 777] ^= 0x0001u;
        Tp3Model bad_r1;
        Tp3Config tc{};
        tc.rank = 1;
        tc.threads = 1;
        tc.max_tokens = 32;
        tc.transport_kind = Tp3TransportKind::LocalCpuFabric;
        CHECK(bad_r1.load_from_memory(cfg, mut, tc, err) == Tp3Status::Ok);
        fabric.reset();
        Tp3Status mst[3]{};
        std::vector<float> mlogits[3];
        std::string merrs[3];
        std::thread t0([&] {
            mst[0] = ranks[0].forward_logits(ids, state_len, question, slots, opts,
                                             Clock::now() + std::chrono::seconds(30), &fabric,
                                             mlogits[0], merrs[0]);
        });
        std::thread t1([&] {
            mst[1] = bad_r1.forward_logits(ids, state_len, question, slots, opts,
                                           Clock::now() + std::chrono::seconds(30), &fabric,
                                           mlogits[1], merrs[1]);
        });
        std::thread t2([&] {
            mst[2] = ranks[2].forward_logits(ids, state_len, question, slots, opts,
                                             Clock::now() + std::chrono::seconds(30), &fabric,
                                             mlogits[2], merrs[2]);
        });
        t0.join();
        t1.join();
        t2.join();
        CHECK(mst[0] == Tp3Status::Ok && mst[1] == Tp3Status::Ok && mst[2] == Tp3Status::Ok);
        CHECK(!bit_equal(mlogits[0], ref_logits));
    }
    std::printf("  full-width d1-2B 24-layer TP3: 0-ULP bit-exact vs 1-node across 48 stages "
                "(%zu exchanges), 1-bit mutation detected\n",
                recs.size());
}

static void test_mini_24layer_burst_isolation_and_faults() {
    const hm::d1::Config cfg = make_mini_d1_config();
    const RawModelWeights raw = make_mini_d1_weights(cfg, 0x5EEDu);
    std::string err;

    SingleNodeReferenceModel ref_model;
    CHECK(ref_model.load_from_memory(cfg, raw, 256, err) == Tp3Status::Ok);

    Tp3Model ranks[3];
    for (uint32_t r = 0; r < 3; ++r) {
        Tp3Config tc{};
        tc.rank = r;
        tc.threads = (r == 1u) ? 1u : 2u; // exercises both single-thread and multi-thread pool paths
        tc.max_tokens = 256;
        tc.prefix_rows = 93;
        tc.transport_kind = Tp3TransportKind::LocalCpuFabric;
        CHECK(ranks[r].load_from_memory(cfg, raw, tc, err) == Tp3Status::Ok);
        // Exercises exact 1/32 scaled odd-width conv shards (22, 21, 21) and FFN (80, 80, 80).
        CHECK(ranks[r].shard_plan().conv_shards[r] == (r == 0 ? 22 : 21));
        CHECK(ranks[r].shard_plan().ffn_shards[r] == 80);
        CHECK(ranks[r].shard_plan().q_heads[r] == (r == 0 ? 6 : 5));
    }

    // 1) Warm-prefix 48-stage schedule verification (T=145, warm_cached=93 -> live=52, nq=2).
    {
        std::vector<int> ids(145);
        for (int i = 0; i < 145; ++i) ids[size_t(i)] = (i * 7 + 3) % cfg.vocab;
        std::vector<int> question(145, -1);
        question[141] = 1;
        question[142] = 1;
        question[143] = 2;
        question[144] = 2;
        const std::vector<size_t> slots = {142, 144};
        const std::vector<int> opts = {10, 20, 30, 40};

        LocalCpuTp3Transport fabric(128u);
        Tp3Status st[3]{};
        std::vector<float> logits[3];
        run_3rank_forward(ranks, fabric, ids, 141, question, slots, opts,
                          Clock::now() + std::chrono::seconds(10), st, logits);
        for (auto status : st) CHECK(status == Tp3Status::Ok);
        fabric.reset();
        ids[93] ^= 1; // first live row changes, cached convolution history still matters
        std::vector<float> expected;
        CHECK(ref_model.forward_logits(ids, 141, question, slots, opts, expected, err) == Tp3Status::Ok);
        run_3rank_forward(ranks, fabric, ids, 141, question, slots, opts,
                          Clock::now() + std::chrono::seconds(10), st, logits, 93);
        for (int r = 0; r < 3; ++r) CHECK(st[r] == Tp3Status::Ok);
        CHECK(bit_equal(logits[0], logits[1]) && bit_equal(logits[0], logits[2]));
        for (const auto &result : logits) CHECK(bit_equal(result, expected));
        CHECK(fabric.distinct_stage_count() == 48u);
        const auto recs = fabric.recorded_exchanges();
        // Slots 142 and 144 require nine distinct convolution inputs, rows 136..144.
        uint32_t c_live = 0, c_t = 0, c_m22 = 0, c_mout = 0;
        for (const auto &rec : recs) {
            if (rec.tag.phase != Tp3ExchangePhase::OutputColAllGatherFp32) continue;
            if (rec.tag.layer_idx < 2) {
                CHECK(rec.tag.rows == 52u);
                ++c_live;
            } else if (rec.tag.layer_idx < 22) {
                CHECK(rec.tag.rows == 145u);
                ++c_t;
            } else if (rec.tag.layer_idx == 22) {
                CHECK(rec.tag.rows == 9u);
                ++c_m22;
            } else {
                CHECK(rec.tag.rows == 2u);
                ++c_mout;
            }
        }
        CHECK(c_live == 4u && c_t == 40u && c_m22 == 2u && c_mout == 2u);
        // Exactly twelve live rows is outside the warm-cache contract.
        fabric.reset();
        run_3rank_forward(ranks, fabric, std::vector<int>(ids.begin(), ids.begin() + 105),
                          105, std::vector<int>(105, -1), {104}, opts,
                          Clock::now() + std::chrono::seconds(10), st, logits, 93);
        for (int r = 0; r < 3; ++r) {
            CHECK(st[r] == Tp3Status::InvalidArgument);
            CHECK(bit_equal(logits[r], expected));
        }
        CHECK(fabric.recorded_exchanges().empty());
        ids[92] ^= 1;
        fabric.reset();
        run_3rank_forward(ranks, fabric, ids, 141, question, slots, opts,
                          Clock::now() + std::chrono::seconds(10), st, logits, 93);
        for (int r = 0; r < 3; ++r) {
            CHECK(st[r] == Tp3Status::InvalidArgument);
            CHECK(bit_equal(logits[r], expected));
        }
        CHECK(fabric.recorded_exchanges().empty());
    }

    // 2) 7-owner block-diagonal burst: 48 shared stages, 0-ULP vs solo TP3 AND 1-node reference.
    const int lens[7] = {9, 10, 11, 12, 13, 14, 15};
    std::vector<Tp3OwnerRequest> owners(7);
    std::vector<std::vector<float>> ref_owner_logits(7);
    for (int u = 0; u < 7; ++u) {
        auto &o = owners[size_t(u)];
        o.ids.resize(size_t(lens[u]));
        for (int t = 0; t < lens[u]; ++t) o.ids[size_t(t)] = (u * 31 + t * 13 + 5) % cfg.vocab;
        o.state_len = lens[u] - 4;
        o.question.assign(size_t(lens[u]), -1);
        o.question[size_t(lens[u] - 4)] = 1;
        o.question[size_t(lens[u] - 3)] = 1;
        o.question[size_t(lens[u] - 2)] = 2;
        o.question[size_t(lens[u] - 1)] = 2;
        o.answer_slots = {size_t(lens[u] - 3), size_t(lens[u] - 1)};
        o.option_ids = {1, 2, 3, 4};
        CHECK(ref_model.forward_logits(o.ids, o.state_len, o.question, o.answer_slots, o.option_ids,
                                       ref_owner_logits[size_t(u)], err) == Tp3Status::Ok);
    }

    auto run_burst_3rank = [&](LocalCpuTp3Transport &fabric, const std::vector<Tp3OwnerRequest> &reqs,
                               uint32_t m_cap, Clock::time_point deadline, Tp3Status st[3],
                               std::vector<Tp3OwnerResult> res[3]) {
        std::string errs[3];
        std::thread threads[3];
        for (int r = 0; r < 3; ++r) {
            threads[r] = std::thread([&, r] {
                st[r] = ranks[r].forward_logits_burst(reqs, m_cap, deadline, &fabric, res[r],
                                                      errs[r]);
            });
        }
        for (auto &t : threads) t.join();
    };

    LocalCpuTp3Transport fabric(128u);
    Tp3Status bst[3]{};
    std::vector<Tp3OwnerResult> bres[3];
    run_burst_3rank(fabric, owners, kDefaultMcapRows, Clock::now() + std::chrono::seconds(10), bst,
                    bres);
    CHECK(fabric.distinct_stage_count() == 48u);
    for (int r = 0; r < 3; ++r) {
        CHECK(bst[r] == Tp3Status::Ok);
        CHECK(bres[r].size() == 7u);
        for (int u = 0; u < 7; ++u) {
            CHECK(bres[r][size_t(u)].status == Tp3Status::Ok);
            CHECK(bit_equal(bres[r][size_t(u)].logits, ref_owner_logits[size_t(u)]));
        }
    }

    // 3) 42/42 ordered cross-owner mutation isolation tests (0-ULP victim isolation).
    int mut_checks = 0;
    for (int u = 0; u < 7; ++u) {
        for (int v = 0; v < 7; ++v) {
            if (u == v) continue;
            std::vector<Tp3OwnerRequest> mut = owners;
            mut[size_t(u)].ids[0] = (mut[size_t(u)].ids[0] + 17) % cfg.vocab;
            if ((u + v) % 3 == 0) mut[size_t(u)].state_len = std::max(1, mut[size_t(u)].state_len - 1);
            fabric.reset();
            Tp3Status mst[3]{};
            std::vector<Tp3OwnerResult> mres[3];
            run_burst_3rank(fabric, mut, kDefaultMcapRows, Clock::now() + std::chrono::seconds(10),
                            mst, mres);
            CHECK(mst[0] == Tp3Status::Ok && mst[1] == Tp3Status::Ok && mst[2] == Tp3Status::Ok);
            CHECK(bit_equal(mres[0][size_t(v)].logits, ref_owner_logits[size_t(v)]));
            ++mut_checks;
        }
    }
    CHECK(mut_checks == 42);

    // 4) Pre-cancelled owner isolation & M_cap fail-closed admission check.
    {
        std::vector<Tp3OwnerRequest> req = owners;
        req[2].pre_cancelled = true;
        fabric.reset();
        Tp3Status cst[3]{};
        std::vector<Tp3OwnerResult> cres[3];
        run_burst_3rank(fabric, req, kDefaultMcapRows, Clock::now() + std::chrono::seconds(10), cst,
                        cres);
        CHECK(cst[0] == Tp3Status::Ok);
        CHECK(cres[0][2].status == Tp3Status::Cancelled && cres[0][2].logits.empty());
        for (int v = 0; v < 7; ++v) {
            if (v == 2) continue;
            CHECK(bit_equal(cres[0][size_t(v)].logits, ref_owner_logits[size_t(v)]));
        }

        // Single owner exceeding m_cap fails closed with untouched results.
        std::vector<Tp3OwnerResult> sentinel(7);
        sentinel[0].logits = {42.0f};
        std::vector<Tp3OwnerResult> out_cap = sentinel;
        CHECK(ranks[0].forward_logits_burst(owners, 12u, Clock::now() + std::chrono::seconds(5),
                                            &fabric, out_cap, err) == Tp3Status::BatchCapExceeded);
        CHECK(bit_equal(out_cap[0].logits, sentinel[0].logits));
    }

    // 5) Fault / timeout / NaN fail-closed suite (atomic: caller outputs untouched on failure).
    const std::vector<float> sentinel_logits(owners[0].answer_slots.size() * owners[0].option_ids.size(),
                                             4242.5f);
    auto check_fault = [&](const LocalCpuTp3Transport::FaultConfig &fc, Clock::time_point dl,
                           Tp3Status want_st) {
        fabric.reset(fc);
        Tp3Status fst[3]{};
        std::vector<float> fout[3] = {sentinel_logits, sentinel_logits, sentinel_logits};
        run_3rank_forward(ranks, fabric, owners[0].ids, owners[0].state_len, owners[0].question,
                          owners[0].answer_slots, owners[0].option_ids, dl, fst, fout);
        for (int r = 0; r < 3; ++r) {
            CHECK(fst[r] == want_st);
            CHECK(bit_equal(fout[r], sentinel_logits));
        }
    };

    // Missing rank before compute.
    {
        LocalCpuTp3Transport::FaultConfig fc{};
        fc.missing_rank = 1;
        check_fault(fc, Clock::now() + std::chrono::seconds(5), Tp3Status::PeerLost);
        CHECK(fabric.recorded_exchanges().empty());
    }
    // Mid-forward rank drop at first, middle, last stage.
    for (int stage : {0, 23, 47}) {
        LocalCpuTp3Transport::FaultConfig fc{};
        fc.fault_at_stage = stage;
        fc.fault_status = Tp3Status::PeerLost;
        check_fault(fc, Clock::now() + std::chrono::seconds(5), Tp3Status::PeerLost);
    }
    // Peer NaN injection at stage 23 fails closed with NonFinite.
    {
        LocalCpuTp3Transport::FaultConfig fc{};
        fc.nonfinite_stage = 23;
        fc.nonfinite_rank = 2;
        check_fault(fc, Clock::now() + std::chrono::seconds(5), Tp3Status::NonFinite);
    }
    // Expired deadline before start.
    {
        LocalCpuTp3Transport::FaultConfig fc{};
        check_fault(fc, Clock::now() - std::chrono::milliseconds(1), Tp3Status::Timeout);
        CHECK(fabric.recorded_exchanges().empty());
    }
    // Hung peer rank at stage 10 bounded by absolute deadline (must return < 500 ms).
    {
        LocalCpuTp3Transport::FaultConfig fc{};
        fc.hang_stage = 10;
        fc.hang_rank = 2;
        const auto t0 = Clock::now();
        check_fault(fc, t0 + std::chrono::milliseconds(8), Tp3Status::Timeout);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        CHECK(ms >= 1 && ms < 500);
    }
    std::printf("  mini 24-layer TP3 burst/isolation/faults: 7-owner 0-ULP, 42/42 mutations, "
                "all faults fail-closed OK\n");
}

static void test_roce_adapter_offline_protocol(bool sharded) {
    // Offline CPU protocol verification of RoceTp3Transport via HmRdmaAllGatherOps vtable
    // (zero RDMA device access).
    struct MockRdmaHub {
        LocalCpuTp3Transport fabric{128u};
        std::atomic<int> health_rc{0};
        std::atomic<int> ag_rc{0};
        std::atomic<uint64_t> calls{0};
    };
    struct MockRankHandle {
        MockRdmaHub *hub = nullptr;
        uint32_t rank = 0;
        uint32_t seq = 0;
    };

    auto health_fn = [](const hm_rdma_engine_t *eng) -> hm_transport_status_t {
        return hm_transport_status_t(
            reinterpret_cast<const MockRankHandle *>(eng)->hub->health_rc.load());
    };
    auto ag_fn = [](hm_rdma_engine_t *eng, uint32_t /*slot*/,
                    const size_t rank_offsets[kWorldSize], const size_t rank_bytes[kWorldSize],
                    const void *local_src, void *full_dst) -> hm_transport_status_t {
        auto *h = reinterpret_cast<MockRankHandle *>(eng);
        const int inject = h->hub->ag_rc.load();
        if (inject != 0) return hm_transport_status_t(inject);
        h->hub->calls.fetch_add(1u, std::memory_order_relaxed);
        Tp3CollectiveTag tag{};
        tag.seq = h->seq++;
        tag.stage_idx = tag.seq / 2u;
        tag.phase = (tag.seq % 2u == 0u) ? Tp3ExchangePhase::InputKAllGatherBf16
                                         : Tp3ExchangePhase::OutputColAllGatherFp32;
        tag.wire_dtype = (tag.seq % 2u == 0u) ? Tp3WireDtype::Bf16 : Tp3WireDtype::Fp32;
        std::string err;
        Tp3Status st = h->hub->fabric.allgather_bytes(
            h->rank, tag, rank_offsets, rank_bytes, local_src, full_dst,
            Clock::now() + std::chrono::seconds(5), err);
        return st == Tp3Status::Ok ? HM_TRANSPORT_OK : hm_transport_status_t(int(st));
    };

    // Validation checks on RoceTp3Transport::create.
    std::string err;
    std::unique_ptr<RoceTp3Transport> bad_t;
    HmRdmaAllGatherOps empty_ops{};
    CHECK(RoceTp3Transport::create(0, empty_ops, bad_t, err) == Tp3Status::MissingTransport);
    CHECK(RoceTp3Transport::create(3, empty_ops, bad_t, err) == Tp3Status::InvalidArgument);

    // End-to-end 24-layer 3-rank forward through 3 RoceTp3Transport adapters.
    const hm::d1::Config cfg = make_mini_d1_config();
    const RawModelWeights raw = make_mini_d1_weights(cfg, 0xABCDu);
    SingleNodeReferenceModel ref_model;
    CHECK(ref_model.load_from_memory(cfg, raw, 64, err) == Tp3Status::Ok);

    MockRdmaHub hub;
    MockRankHandle handles[3];
    std::unique_ptr<RoceTp3Transport> transports[3];
    Tp3Model models[3];
    for (uint32_t r = 0; r < 3; ++r) {
        handles[r] = MockRankHandle{&hub, r, 0u};
        HmRdmaAllGatherOps ops{};
        ops.engine = reinterpret_cast<hm_rdma_engine_t *>(&handles[r]);
        ops.slots = 64u;
        ops.max_payload_bytes = 80u * 1024u * 1024u;
        ops.collective_timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS;
        ops.require_explicit_epoch = true;
        ops.health = health_fn;
        ops.allgather_bytes = ag_fn;
        CHECK(RoceTp3Transport::create(r, ops, transports[r], err) == Tp3Status::Ok);
        CHECK(transports[r]->kind() == Tp3TransportKind::RoceRdma);

        Tp3Config tc{};
        tc.rank = r;
        tc.threads = 1;
        tc.max_tokens = 64;
        tc.shard_vocab = sharded;
        tc.transport_kind = Tp3TransportKind::RoceRdma;
        CHECK(models[r].load_from_memory(cfg, raw, tc, err) == Tp3Status::Ok);
    }

    const std::vector<int> ids = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20};
    const std::vector<int> question = {-1, -1, -1, -1, -1, -1, 1, 1, 2, 2};
    const std::vector<size_t> slots = {7, 9};
    const std::vector<int> opts = {1, 105, 209};
    std::vector<float> ref_logits;
    CHECK(ref_model.forward_logits(ids, 6, question, slots, opts, ref_logits, err) == Tp3Status::Ok);

    const uint64_t exchanges = sharded ? 98 : 96;
    for (int iter = 0; iter < 2; ++iter) {
        Tp3Status rst[3]{};
        std::vector<float> rlogits[3];
        std::string rerrs[3];
        std::thread threads[3];
        for (int r = 0; r < 3; ++r) {
            threads[r] = std::thread([&, r] {
                rst[r] = models[r].forward_logits(ids, 6, question, slots, opts,
                                                  Clock::now() + std::chrono::seconds(10),
                                                  transports[r].get(), rlogits[r], rerrs[r]);
            });
        }
        for (auto &t : threads) t.join();
        for (int r = 0; r < 3; ++r) {
            CHECK(rst[r] == Tp3Status::Ok);
            CHECK(bit_equal(rlogits[r], ref_logits));
            CHECK(transports[r]->completed_exchanges() == uint64_t(iter + 1) * exchanges);
            CHECK(transports[r]->current_epoch() == uint64_t(iter + 1));
            CHECK(transports[r]->exchanges_in_epoch() == exchanges);
        }
    }

    const Tp3OwnerRequest owner{ids, 6, question, slots, opts, false};
    std::vector<Tp3OwnerResult> results[3];
    Tp3Status statuses[3]{};
    std::thread workers[3];
    for (int r = 0; r < 3; ++r) {
        workers[r] = std::thread([&, r] {
            std::string error;
            statuses[r] = models[r].forward_logits_burst({owner, owner}, 12,
                Clock::now() + std::chrono::seconds(10), transports[r].get(), results[r], error);
        });
    }
    for (auto &worker : workers) worker.join();
    for (int r = 0; r < 3; ++r) {
        CHECK(statuses[r] == Tp3Status::Ok && results[r].size() == 2);
        for (const auto &item : results[r])
            CHECK(item.status == Tp3Status::Ok && bit_equal(item.logits, ref_logits));
        CHECK(transports[r]->current_epoch() == 3);
        CHECK(transports[r]->exchanges_in_epoch() == 2 * exchanges);
        CHECK(transports[r]->completed_exchanges() == 4 * exchanges);
    }
    CHECK(transports[0]->begin_epoch(4, err) == Tp3Status::Ok);
    std::vector<float> sentinel{42};
    CHECK(models[0].forward_logits(ids, 6, question, slots, opts,
        Clock::now() + std::chrono::seconds(1), transports[0].get(), sentinel, err)
        == Tp3Status::SequenceMismatch);
    CHECK(sentinel == std::vector<float>{42});
    CHECK(transports[0]->completed_exchanges() == 4 * exchanges);

    // Fail-closed protocol checks on RoceTp3Transport: unhealthy peer, bad seq, lossy BF16 output.
    hub.health_rc.store(11); // HM_TRANSPORT_E_RDMA_PORT_DOWN
    CHECK(transports[0]->check_health(0, err) == Tp3Status::PeerLost);
    hub.health_rc.store(0);

    Tp3CollectiveTag bad_tag{};
    bad_tag.epoch = 4;
    bad_tag.seq = 999u; // out of order
    bad_tag.phase = Tp3ExchangePhase::OutputColAllGatherFp32;
    bad_tag.wire_dtype = Tp3WireDtype::Fp32;
    size_t offs[3] = {0, 16, 32}, bytes[3] = {16, 16, 16};
    uint8_t src[16]{}, dst[48]{};
    CHECK(transports[0]->allgather_bytes(0, bad_tag, offs, bytes, src, dst,
                                         Clock::now() + std::chrono::seconds(1), err) ==
          Tp3Status::SequenceMismatch);
    bad_tag.seq = 96u;
    bad_tag.wire_dtype = Tp3WireDtype::Bf16;
    CHECK(transports[0]->allgather_bytes(0, bad_tag, offs, bytes, src, dst,
                                         Clock::now() + std::chrono::seconds(1), err) ==
          Tp3Status::LossyWireRejected);
    std::printf("  strict RoCE mock: %zu exchanges per batch, 3 epochs, 0 ULP\n", size_t(exchanges));
}

int main() {
    test_d1_2b_shard_plan_and_impossibilities();
    test_splitk_impossibility_witness_vs_fullk_zero_ulp();
    test_full_width_d1_2b_24layer_zero_ulp();
    test_mini_24layer_burst_isolation_and_faults();
    test_roce_adapter_offline_protocol(false);
    test_roce_adapter_offline_protocol(true);
    std::printf("test_tp3_sharding: ok\n");
    return 0;
}
