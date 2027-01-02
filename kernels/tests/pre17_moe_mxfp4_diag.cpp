// Standalone native differential diagnostic for pre17 MXFP4 MoE decode
// (dedup/fused schedule) against grouped prefill and the pre17 exact oracle
// ordering.  Built with g++ against the prebuilt gfx1151
// libhalomesh_kernels.a.  --self-test runs no HIP calls; --run-device is for
// the parent hardware run only.
#include "pre17_linear_moe_common.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace pre17diag;

namespace {

constexpr const char *kTest = "moe";
constexpr unsigned kK = 5120;
constexpr unsigned kH = 768;
constexpr unsigned kDefaultExperts = 64;
constexpr unsigned kMaxM = 65;
constexpr uint64_t kSeed = 0x1700a0e1b2c3d4e5ull;
const vector<unsigned> kDefaultM = {1, 2, 6, 7, 8, 12, 16, 17, 32, 33, 64, 65};

void usage(const char *argv0) {
    std::fprintf(stderr,
                 "usage: %s --self-test | --run-device [--m-list a,b,...] "
                 "[--experts N] [--oracle-rows N]\n",
                 argv0);
}

bool parse_m_list(const char *text, vector<unsigned> &out) {
    out.clear();
    const char *p = text;
    while (*p) {
        char *end = nullptr;
        unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || v == 0 || v > kMaxM) return false;
        out.push_back(unsigned(v));
        p = end;
        if (*p == ',') ++p;
        else if (*p != '\0') return false;
    }
    return !out.empty();
}

void check_hip(hipError_t rc, const char *where) {
    if (rc == hipSuccess) return;
    std::fprintf(stderr, "pre17_moe_mxfp4_diag: HIP error at %s: %s\n", where,
                 hipGetErrorString(rc));
    std::printf("{\"k\":\"fatal\",\"test\":\"%s\",\"where\":\"%s\"}\n", kTest, where);
    std::exit(3);
}

template <class T> struct DevBuf {
    T *p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t count) { alloc(count); }
    explicit DevBuf(const vector<T> &v) : DevBuf(v.size()) {
        if (!v.empty())
            check_hip(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
                      "hipMemcpy H2D");
    }
    void alloc(size_t count) {
        n = count;
        check_hip(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() {
        if (p) check_hip(hipFree(p), "hipFree");
    }
};

struct DeviceContext {
    DevBuf<uint32_t> err{1};
    hm_context ctx{nullptr, err.p};
    void clear_error() { check_hip(hipMemsetAsync(err.p, 0, sizeof(uint32_t), nullptr), "clear error"); }
    uint32_t read_error() {
        check_hip(hipStreamSynchronize(nullptr), "stream sync");
        uint32_t v = 0;
        check_hip(hipMemcpy(&v, err.p, sizeof(v), hipMemcpyDeviceToHost), "read error");
        return v;
    }
};

bool launch_valid(DeviceContext &d, const char *name, hm_status_t st, bool &any_error) {
    uint32_t err = d.read_error();
    bool ok = st == HM_OK && err == 0;
    if (!ok) {
        any_error = true;
        print_event("api_fail", kTest, name, "valid", err, st, err, false);
    }
    return ok;
}

size_t align16(size_t v) { return (v + 15u) & ~size_t(15u); }

size_t moe_data_bytes(const MoeWeights &w) {
    size_t total = 0;
    for (const auto &e : w.routed) {
        total = align16(total) + e.w1.data.size();
        total = align16(total) + e.w3.data.size();
        total = align16(total) + e.w2.data.size();
    }
    total = align16(total) + w.shared.w1.data.size();
    total = align16(total) + w.shared.w3.data.size();
    total = align16(total) + w.shared.w2.data.size();
    return align16(total);
}

size_t moe_scale_bytes(const MoeWeights &w) {
    size_t total = 0;
    for (const auto &e : w.routed) {
        total = align16(total) + e.w1.scales.size();
        total = align16(total) + e.w3.scales.size();
        total = align16(total) + e.w2.scales.size();
    }
    total = align16(total) + w.shared.w1.scales.size();
    total = align16(total) + w.shared.w3.scales.size();
    total = align16(total) + w.shared.w2.scales.size();
    return align16(total);
}

struct DeviceWeights {
    DevBuf<uint8_t> data_pool, scale_pool;
    vector<hm_expert> host;
    DevBuf<hm_expert> dev;

    explicit DeviceWeights(const MoeWeights &w) : host(w.experts + 1u) {
        data_pool.alloc(moe_data_bytes(w));
        scale_pool.alloc(moe_scale_bytes(w));
        size_t doff = 0, soff = 0;
        auto add = [&](const MoeMatrix &m, hm_weights &out) {
            doff = align16(doff);
            soff = align16(soff);
            check_hip(hipMemcpy(data_pool.p + doff, m.data.data(), m.data.size(),
                                hipMemcpyHostToDevice), "upload weight data");
            out.data = data_pool.p + doff;
            doff += m.data.size();
            check_hip(hipMemcpy(scale_pool.p + soff, m.scales.data(), m.scales.size(),
                                hipMemcpyHostToDevice), "upload weight scales");
            out.scales = scale_pool.p + soff;
            soff += m.scales.size();
        };
        for (unsigned e = 0; e < w.experts; ++e) {
            add(w.routed[e].w1, host[e].w1);
            add(w.routed[e].w3, host[e].w3);
            add(w.routed[e].w2, host[e].w2);
        }
        add(w.shared.w1, host[w.experts].w1);
        add(w.shared.w3, host[w.experts].w3);
        add(w.shared.w2, host[w.experts].w2);
        dev.alloc(host.size());
        check_hip(hipMemcpy(dev.p, host.data(), host.size() * sizeof(hm_expert),
                            hipMemcpyHostToDevice), "upload experts");
    }
};

size_t dedup_bytes(unsigned m, unsigned experts) {
    return hm_moe_decode_dedup_scratch_bytes(m, kK, kH, experts, 6);
}

size_t grouped_bytes(unsigned m, unsigned experts) {
    return hm_moe_grouped_scratch_bytes(m, kK, kH, experts);
}

size_t persistent_bytes(unsigned m) {
    return size_t(m) * (((kK + 7u * kH) / 32u) * HM_GROUP_BYTES + 7u * sizeof(uint32_t));
}

// ------------------------------ self-test ------------------------------
bool self_test_moe() {
    if (!self_test_common()) return false;
    {
        vector<uint32_t> a = {1, 2, 3}, b = a;
        CompareResult r = compare_u32(a.data(), b.data(), a.size());
        PRE17_EXPECT(r.exact());
        b[1] ^= 1u;
        r = compare_u32(a.data(), b.data(), a.size());
        PRE17_EXPECT(!r.exact() && r.mismatches == 1 && r.first == 1);

        // CSR builder is a valid permutation for every shared prefix.
        constexpr unsigned m = 4, experts = 8, k = 128, hidden = 64;
        auto x = make_activation_rows(0x444u, m, 1, k);
        auto w = make_moe_weights(0x555u, experts, hidden, k);
        vector<uint32_t> ids(m * 6);
        vector<float> routes(m * 6);
        SplitMix64 rng(0x666u);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned s = 0; s < 6; ++s) {
                ids[r * 6 + s] = (r + s) % experts;
                routes[r * 6 + s] = float(1u + rng.u32() % 31u) / 64.f;
            }
        Csr csr;
        PRE17_EXPECT(build_csr(ids, m, experts, csr));
        PRE17_EXPECT(csr.jobs.size() == ids.size());
        vector<uint8_t> seen(ids.size(), 0);
        for (uint32_t slot : csr.jobs) PRE17_EXPECT(slot < ids.size() && !seen[slot]++);
        // Small oracle equality was checked in self_test_common; verify the
        // generator keeps all blocks finite for a full-K fixture.
        auto big = make_activation_rows(0x777u, 1, 1, 512);
        for (hm_bf16 v : big) PRE17_EXPECT(bf16_finite(v));
    }
    std::printf("{\"k\":\"selftest\",\"test\":\"moe\",\"what\":\"oracle\",\"ok\":1}\n");
    return true;
}

// --------------------------- misuse / error checks ---------------------
struct MisuseStats {
    unsigned checks = 0, failed = 0;
};

void record_misuse(MisuseStats &s, const char *name, hm_status_t st, uint32_t err, bool expected,
                   bool &any_error) {
    ++s.checks;
    if (!expected) {
        ++s.failed;
        any_error = true;
        print_event("misuse", kTest, name, "HM_INVALID_ARGUMENT", err, st, err, false);
    }
}

void run_misuse(DeviceContext &d, DeviceWeights &dw, unsigned experts, MisuseStats &stats,
                bool &any_error) {
    // Scratch-size query invalid dimensions (pure host, no launch).
    const size_t qbad[] = {hm_moe_decode_dedup_scratch_bytes(0, kK, kH, experts, 6),
                           hm_moe_decode_dedup_scratch_bytes(65, kK, kH, experts, 6),
                           hm_moe_decode_dedup_scratch_bytes(1, kK + 1, kH, experts, 6),
                           hm_moe_decode_dedup_scratch_bytes(1, kK, kH, 5, 6),
                           hm_moe_decode_dedup_scratch_bytes(1, kK, kH, experts, 7),
                           hm_moe_grouped_scratch_bytes(0, kK, kH, experts),
                           hm_moe_grouped_scratch_bytes(1, kK, kH, 5)};
    for (size_t v : qbad) {
        bool ok = v == 0;
        ++stats.checks;
        if (!ok) {
            ++stats.failed;
            any_error = true;
            print_event("misuse", kTest, "scratch_query", "zero", 0, HM_INVALID_ARGUMENT, 0, false);
        }
    }

    const size_t dbytes = dedup_bytes(2, experts);
    const size_t gbytes = grouped_bytes(2, experts);
    DevBuf<uint8_t> dscratch(dbytes), gscratch(gbytes), pscratch(persistent_bytes(16));
    DevBuf<float> fy(size_t(2) * kK), flogits(size_t(2) * experts), fbias(experts);
    DevBuf<uint32_t> fids(12), foffs(experts + 1), fjobs(12);
    DevBuf<float> froutes(12);
    DevBuf<hm_bf16> fx(size_t(2) * kK);

    auto expect_invalid = [&](const char *name, hm_status_t st) {
        uint32_t err = d.read_error();
        bool ok = st == HM_INVALID_ARGUMENT && err == 0;
        record_misuse(stats, name, st, err, ok, any_error);
        d.clear_error();
    };
    d.clear_error();
    hm_moe_dedup md{};
    md.x = fx.p;
    md.expert = dw.dev.p;
    md.ids = fids.p;
    md.routes = froutes.p;
    md.scratch = dscratch.p;
    md.scratch_bytes = dbytes;
    md.y = fy.p;
    md.m = 2;
    md.k = kK;
    md.hidden = kH;
    md.experts = experts;
    md.topk = 6;

    auto pbad = md;
    pbad.m = 0;
    expect_invalid("dedup_zero_m", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.m = 65;
    expect_invalid("dedup_m65", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.scratch_bytes = dbytes - 1;
    expect_invalid("dedup_short_scratch", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.x = nullptr;
    expect_invalid("dedup_null_x", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.expert = nullptr;
    expect_invalid("dedup_null_expert", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.ids = nullptr;
    expect_invalid("dedup_null_ids", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.routes = nullptr;
    expect_invalid("dedup_null_routes", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.scratch = nullptr;
    expect_invalid("dedup_null_scratch", hm_moe_decode_dedup(d.ctx, pbad));
    pbad = md;
    pbad.y = nullptr;
    expect_invalid("dedup_null_y", hm_moe_decode_dedup(d.ctx, pbad));

    hm_moe_grouped gp{};
    gp.x = fx.p;
    gp.expert = dw.dev.p;
    gp.offsets = foffs.p;
    gp.jobs = fjobs.p;
    gp.routes = froutes.p;
    gp.scratch = gscratch.p;
    gp.scratch_bytes = gbytes;
    gp.y = fy.p;
    gp.m = 2;
    gp.k = kK;
    gp.hidden = kH;
    gp.experts = experts;
    auto gbad = gp;
    gbad.m = 0;
    expect_invalid("grouped_zero_m", hm_moe_grouped_prefill(d.ctx, gbad));
    gbad = gp;
    gbad.scratch_bytes = gbytes - 1;
    expect_invalid("grouped_short_scratch", hm_moe_grouped_prefill(d.ctx, gbad));
    gbad = gp;
    gbad.offsets = nullptr;
    expect_invalid("grouped_null_offsets", hm_moe_grouped_prefill(d.ctx, gbad));
    gbad = gp;
    gbad.jobs = nullptr;
    expect_invalid("grouped_null_jobs", hm_moe_grouped_prefill(d.ctx, gbad));
    gbad = gp;
    gbad.expert = nullptr;
    expect_invalid("grouped_null_expert", hm_moe_grouped_prefill(d.ctx, gbad));

    hm_moe pmd{};
    pmd.x = fx.p;
    pmd.expert = dw.dev.p;
    pmd.ids = fids.p;
    pmd.routes = froutes.p;
    pmd.groups = pscratch.p;
    pmd.y = fy.p;
    pmd.m = 2;
    pmd.k = kK;
    pmd.hidden = kH;
    pmd.experts = experts;
    pmd.poll_limit = 1u << 26;
    auto pmdbad = pmd;
    pmdbad.m = 17;
    expect_invalid("persistent_m17", hm_moe_persistent_fast(d.ctx, pmdbad, 160));
    pmdbad = pmd;
    pmdbad.x = nullptr;
    expect_invalid("persistent_null_x", hm_moe_persistent_fast(d.ctx, pmdbad, 160));
    pmdbad = pmd;
    pmdbad.groups = nullptr;
    expect_invalid("persistent_null_groups", hm_moe_persistent_fast(d.ctx, pmdbad, 160));
    expect_invalid("persistent_zero_blocks", hm_moe_persistent_fast(d.ctx, pmd, 0));

    auto fbad = md;
    fbad.m = 1;
    expect_invalid("fused_m1", hm_topk6_dedup_schedule(d.ctx, flogits.p, fbias.p, fids.p,
                                                       froutes.p, fbad, 0));
    fbad = md;
    fbad.m = 9;
    expect_invalid("fused_m9", hm_topk6_dedup_schedule(d.ctx, flogits.p, fbias.p, fids.p,
                                                       froutes.p, fbad, 0));
    fbad = md;
    fbad.topk = 5;
    expect_invalid("fused_topk5", hm_topk6_dedup_schedule(d.ctx, flogits.p, fbias.p, fids.p,
                                                          froutes.p, fbad, 0));
    expect_invalid("fused_round2", hm_topk6_dedup_schedule(d.ctx, flogits.p, fbias.p, fids.p,
                                                           froutes.p, md, 2));
    expect_invalid("fused_null_logits", hm_topk6_dedup_schedule(d.ctx, nullptr, fbias.p, fids.p,
                                                                froutes.p, md, 0));
    expect_invalid("route_zero_rows", hm_moe_route_topk6_fp32(d.ctx, flogits.p, fbias.p, fids.p,
                                                              froutes.p, nullptr, nullptr, nullptr,
                                                              0, experts));
    expect_invalid("route_bad_experts", hm_moe_route_topk6_fp32(d.ctx, flogits.p, fbias.p, fids.p,
                                                                froutes.p, nullptr, nullptr, nullptr,
                                                                1, 5));
}

void run_invalid_marks(DeviceContext &d, DeviceWeights &dw, unsigned experts,
                       const vector<hm_bf16> &x_host, const vector<uint32_t> &ids_host,
                       const vector<float> &routes_host, bool &any_error, unsigned &invalid_marks) {
    (void)invalid_marks;
    constexpr unsigned m = 2;
    const size_t need = dedup_bytes(m, experts);
    vector<hm_bf16> xs(x_host.begin(), x_host.begin() + size_t(m) * kK);
    vector<uint32_t> is(ids_host.begin(), ids_host.begin() + size_t(m) * 6);
    vector<float> rs(routes_host.begin(), routes_host.begin() + size_t(m) * 6);
    DevBuf<uint8_t> scratch(need);
    DevBuf<hm_bf16> dx(xs);
    DevBuf<float> dy(size_t(m) * kK);
    DevBuf<uint32_t> ids(is);
    DevBuf<uint32_t> bad_ids(size_t(m) * 6);
    DevBuf<float> routes(rs);
    DevBuf<float> bad_routes(size_t(m) * 6);
    DevBuf<hm_bf16> bad_x(size_t(m) * kK);
    check_hip(hipMemcpy(bad_ids.p, ids.p, size_t(m) * 6 * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice), "copy bad ids");
    check_hip(hipMemcpy(bad_routes.p, routes.p, size_t(m) * 6 * sizeof(float),
                        hipMemcpyDeviceToDevice), "copy bad routes");
    check_hip(hipMemcpy(bad_x.p, dx.p, size_t(m) * kK * sizeof(hm_bf16),
                        hipMemcpyDeviceToDevice), "copy bad x");

    auto make = [&](const DevBuf<hm_bf16> &x, const DevBuf<uint32_t> &i, const DevBuf<float> &r) {
        hm_moe_dedup p{};
        p.x = x.p;
        p.expert = dw.dev.p;
        p.ids = i.p;
        p.routes = r.p;
        p.scratch = scratch.p;
        p.scratch_bytes = need;
        p.y = dy.p;
        p.m = m;
        p.k = kK;
        p.hidden = kH;
        p.experts = experts;
        p.topk = 6;
        return p;
    };
    auto check = [&](const char *name, hm_moe_dedup p, uint32_t want) {
        d.clear_error();
        hm_status_t st = hm_moe_decode_dedup(d.ctx, p);
        uint32_t err = d.read_error();
        bool ok = st == HM_OK && err == want;
        if (!ok) any_error = true;
        print_event("invalid_case", kTest, name, ok ? "expected" : "unexpected", err, st, err, ok);
        if (ok) {
            vector<float> out(size_t(m) * kK);
            check_hip(hipMemcpy(out.data(), dy.p, out.size() * sizeof(float),
                                hipMemcpyDeviceToHost), "copy invalid moe output");
            unsigned bad = 0;
            for (float v : out) if (!f32_finite(v)) ++bad;
            print_event("invalid_mark", kTest, name, "error_case", bad, st, err, true);
        }
    };
    {
        uint32_t bad = experts; // shared slot is not a valid routed ID
        check_hip(hipMemcpy(bad_ids.p, &bad, sizeof(bad), hipMemcpyHostToDevice), "bad id upload");
        check("invalid_expert_id", make(dx, bad_ids, routes), HM_INVALID_ARGUMENT);
    }
    {
        float bad = std::numeric_limits<float>::quiet_NaN();
        check_hip(hipMemcpy(bad_routes.p, &bad, sizeof(bad), hipMemcpyHostToDevice),
                  "bad route upload");
        check("nonfinite_route", make(dx, ids, bad_routes), HM_NONFINITE);
    }
    {
        hm_bf16 nan = 0x7fc0u;
        check_hip(hipMemcpy(bad_x.p, &nan, sizeof(nan), hipMemcpyHostToDevice),
                  "bad x upload");
        check("nonfinite_activation", make(bad_x, ids, routes), HM_NONFINITE);
    }
}

bool run_device(const vector<unsigned> &m_list, unsigned experts, unsigned oracle_rows_limit) {
    const unsigned max_m = *std::max_element(m_list.begin(), m_list.end());
    const unsigned oracle_rows =
        oracle_rows_limit ? std::min(max_m, oracle_rows_limit) : max_m;
    std::printf("{\"k\":\"run\",\"test\":\"%s\",\"shape\":\"k5120_h768_e%u\",\"max_m\":%u,"
                "\"oracle_rows\":%u}\n", kTest, experts, max_m, oracle_rows);

    MoeWeights hw = make_moe_weights(kSeed, experts, kH, kK);
    vector<hm_bf16> x = make_activation_rows(kSeed ^ 0x3333u, max_m, 1, kK);
    vector<float> logits, bias;
    make_router_inputs(kSeed ^ 0x4444u, max_m, experts, logits, bias);

    DeviceContext d;
    DeviceWeights dw(hw);
    DevBuf<hm_bf16> dx(x);
    DevBuf<float> dlogits(logits), dbias(bias);
    DevBuf<uint32_t> dids(size_t(max_m) * 6);
    DevBuf<float> droutes(size_t(max_m) * 6);

    // Production router defines the shared route slots for every width.
    d.clear_error();
    hm_status_t rst = hm_moe_route_topk6_fp32(d.ctx, dlogits.p, dbias.p, dids.p, droutes.p,
                                              nullptr, nullptr, nullptr, max_m, experts);
    bool any_error = false;
    launch_valid(d, "route_production", rst, any_error);
    vector<uint32_t> ids_full(size_t(max_m) * 6);
    vector<float> routes_full(size_t(max_m) * 6);
    check_hip(hipMemcpy(ids_full.data(), dids.p, ids_full.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost), "copy ids");
    check_hip(hipMemcpy(routes_full.data(), droutes.p, routes_full.size() * sizeof(float),
                        hipMemcpyDeviceToHost), "copy routes");

    bool any_mismatch = false, any_misuse = false;
    unsigned invalid_marks = 0;
    MisuseStats misuse;
    run_misuse(d, dw, experts, misuse, any_error);
    if (misuse.failed) any_misuse = true;
    run_invalid_marks(d, dw, experts, x, ids_full, routes_full, any_error, invalid_marks);

    // Pre17 oracle: tests/oracle.hpp ref::expert order (sequential K32 blocks,
    // BF16 expert partial, ascending routed ID, shared last).
    vector<float> oracle = oracle_moe(x, ids_full, routes_full, hw, oracle_rows, kK, kH);

    const size_t max_dedup_m = std::min(max_m, 64u);
    const size_t dbytes_max = dedup_bytes(unsigned(std::max(1u, unsigned(max_dedup_m))), experts);
    const size_t gbytes_max = grouped_bytes(max_m, experts);
    const size_t pbytes_max = persistent_bytes(16);
    DevBuf<uint8_t> dscratch(dbytes_max), gscratch(gbytes_max), pscratch(pbytes_max);
    DevBuf<float> dy(size_t(max_m) * kK);
    DevBuf<uint32_t> doffsets(experts + 1), djobs(size_t(max_m) * 6);
    DevBuf<uint32_t> fids(size_t(max_m) * 6);
    DevBuf<float> froutes(size_t(max_m) * 6);

    auto report = [&](unsigned m, const char *shape, const char *path, const char *ref,
                      const char *dtype, const CompareResult &cr, hm_status_t st) {
        if (cr.mismatches > 0) any_mismatch = true;
        if (cr.invalid_want > 0) any_error = true;
        invalid_marks += unsigned(cr.invalid_got + cr.invalid_want);
        print_compare(kTest, shape, m, path, ref, dtype, cr, st, 0);
    };
    auto compare_oracle = [&](unsigned m, const char *path, const vector<float> &got,
                              hm_status_t st) {
        if (!oracle_rows) return;
        const unsigned rows = std::min(m, oracle_rows);
        CompareResult cr = compare_f32(got.data(), oracle.data(), size_t(rows) * kK);
        report(m, "k5120_h768", path, "oracle_pre17", "f32", cr, st);
    };

    std::map<unsigned, vector<float>> grouped_out, dedup_out;
    for (unsigned m : m_list) {
        vector<uint32_t> ids_slice(ids_full.begin(), ids_full.begin() + size_t(m) * 6);
        vector<float> routes_slice(routes_full.begin(), routes_full.begin() + size_t(m) * 6);

        // Persistent-fast oracle path: chunks of at most 16 rows (the exact
        // pre17 dedup_bench oracle operation), shared rows untouched.
        vector<float> got_p(size_t(m) * kK);
        hm_status_t st_p = HM_OK;
        for (unsigned r0 = 0; r0 < m; r0 += 16) {
            unsigned cnt = std::min(16u, m - r0);
            hm_moe p{};
            p.x = dx.p + size_t(r0) * kK;
            p.expert = dw.dev.p;
            p.ids = dids.p + size_t(r0) * 6;
            p.routes = droutes.p + size_t(r0) * 6;
            p.groups = pscratch.p;
            p.y = dy.p + size_t(r0) * kK;
            p.m = cnt;
            p.k = kK;
            p.hidden = kH;
            p.experts = experts;
            p.poll_limit = 1u << 26;
            d.clear_error();
            st_p = hm_moe_persistent_fast(d.ctx, p, 160);
            launch_valid(d, "persistent_pre17_oracle", st_p, any_error);
            check_hip(hipMemcpy(got_p.data() + size_t(r0) * kK,
                                dy.p + size_t(r0) * kK, size_t(cnt) * kK * sizeof(float),
                                hipMemcpyDeviceToHost), "copy persistent chunk");
        }
        // Dedup production path (m <= 64 by API contract).
        vector<float> got_d;
        hm_status_t st_d = HM_OK;
        const bool have_dedup = m <= 64;
        if (have_dedup) {
            got_d.resize(size_t(m) * kK);
            hm_moe_dedup md{};
            md.x = dx.p;
            md.expert = dw.dev.p;
            md.ids = dids.p;
            md.routes = droutes.p;
            md.scratch = dscratch.p;
            md.scratch_bytes = dedup_bytes(m, experts);
            md.y = dy.p;
            md.m = m;
            md.k = kK;
            md.hidden = kH;
            md.experts = experts;
            md.topk = 6;
            d.clear_error();
            st_d = hm_moe_decode_dedup(d.ctx, md);
            launch_valid(d, "dedup_production", st_d, any_error);
            check_hip(hipMemcpy(got_d.data(), dy.p, got_d.size() * sizeof(float),
                                hipMemcpyDeviceToHost), "copy dedup");
            dedup_out[m] = got_d;
        }

        // Grouped prefill production path for every width.
        Csr csr;
        if (!build_csr(ids_slice, m, experts, csr)) {
            print_event("internal", kTest, "csr_build", "failed", m, HM_INVALID_ARGUMENT, 0, false);
            return 4;
        }
        check_hip(hipMemcpy(doffsets.p, csr.offsets.data(), csr.offsets.size() * sizeof(uint32_t),
                            hipMemcpyHostToDevice), "upload offsets");
        check_hip(hipMemcpy(djobs.p, csr.jobs.data(), csr.jobs.size() * sizeof(uint32_t),
                            hipMemcpyHostToDevice), "upload jobs");
        vector<float> got_g(size_t(m) * kK);
        hm_moe_grouped gp{};
        gp.x = dx.p;
        gp.expert = dw.dev.p;
        gp.offsets = doffsets.p;
        gp.jobs = djobs.p;
        gp.routes = droutes.p;
        gp.scratch = gscratch.p;
        gp.scratch_bytes = grouped_bytes(m, experts);
        gp.y = dy.p;
        gp.m = m;
        gp.k = kK;
        gp.hidden = kH;
        gp.experts = experts;
        d.clear_error();
        hm_status_t st_g = hm_moe_grouped_prefill(d.ctx, gp);
        launch_valid(d, "grouped_production", st_g, any_error);
        check_hip(hipMemcpy(got_g.data(), dy.p, got_g.size() * sizeof(float),
                            hipMemcpyDeviceToHost), "copy grouped");
        grouped_out[m] = got_g;

        // Exact numeric comparisons: CPU pre17 oracle, pre17 persistent exact
        // oracle, and direct grouped-vs-dedup control on the same rows.
        compare_oracle(m, "grouped", got_g, st_g);
        compare_oracle(m, "persistent", got_p, st_p);
        if (have_dedup) compare_oracle(m, "dedup", got_d, st_d);

        {
            CompareResult cr = compare_f32(got_g.data(), got_p.data(), size_t(m) * kK);
            report(m, "k5120_h768", "grouped", "persistent_pre17", "f32", cr, st_g);
        }
        if (have_dedup) {
            CompareResult cr = compare_f32(got_d.data(), got_p.data(), size_t(m) * kK);
            report(m, "k5120_h768", "dedup", "persistent_pre17", "f32", cr, st_d);
            CompareResult cgd = compare_f32(got_g.data(), got_d.data(), size_t(m) * kK);
            report(m, "k5120_h768", "grouped", "dedup", "f32", cgd, st_g);
        }

        // Fused router + dedup schedule for its production width range 2..8.
        if (m >= 2 && m <= 8 && have_dedup) {
            hm_moe_dedup md_f{};
            md_f.x = dx.p;
            md_f.expert = dw.dev.p;
            md_f.ids = fids.p;
            md_f.routes = froutes.p;
            md_f.scratch = dscratch.p;
            md_f.scratch_bytes = dedup_bytes(m, experts);
            md_f.y = dy.p;
            md_f.m = m;
            md_f.k = kK;
            md_f.hidden = kH;
            md_f.experts = experts;
            md_f.topk = 6;
            d.clear_error();
            hm_status_t st_f = hm_topk6_dedup_schedule(d.ctx, dlogits.p, dbias.p, fids.p,
                                                       froutes.p, md_f, 0);
            launch_valid(d, "fused_production", st_f, any_error);
            vector<uint32_t> fid_out(size_t(m) * 6);
            vector<float> frt_out(size_t(m) * 6), fout(size_t(m) * kK);
            check_hip(hipMemcpy(fid_out.data(), fids.p, fid_out.size() * sizeof(uint32_t),
                                hipMemcpyDeviceToHost), "copy fused ids");
            check_hip(hipMemcpy(frt_out.data(), froutes.p, frt_out.size() * sizeof(float),
                                hipMemcpyDeviceToHost), "copy fused routes");
            check_hip(hipMemcpy(fout.data(), dy.p, fout.size() * sizeof(float),
                                hipMemcpyDeviceToHost), "copy fused output");
            CompareResult ci = compare_u32(fid_out.data(), ids_slice.data(), ids_slice.size());
            report(m, "k5120_h768", "fused_ids", "route_ids", "u32", ci, st_f);
            CompareResult crt = compare_f32(frt_out.data(), routes_slice.data(), routes_slice.size());
            report(m, "k5120_h768", "fused_routes", "route_routes", "f32", crt, st_f);
            CompareResult cro = compare_f32(fout.data(), got_d.data(), fout.size());
            report(m, "k5120_h768", "fused_output", "dedup_separate", "f32", cro, st_f);
        }
    }

    // Shared-row prefix controls against target-only width M=7.
    auto it7g = grouped_out.find(7u);
    auto it7d = dedup_out.find(7u);
    if (it7g != grouped_out.end()) {
        for (unsigned m : m_list) {
            if (m == 7) continue;
            const unsigned rows = std::min(m, 7u);
            CompareResult c = compare_f32(grouped_out[m].data(), it7g->second.data(),
                                          size_t(rows) * kK);
            report(m, "k5120_h768", "grouped", "m7_prefix", "f32", c, HM_OK);
            if (it7d != dedup_out.end() && dedup_out.count(m)) {
                CompareResult d = compare_f32(dedup_out[m].data(), it7d->second.data(),
                                              size_t(rows) * kK);
                report(m, "k5120_h768", "dedup", "m7_prefix", "f32", d, HM_OK);
            }
        }
    }

    std::printf("{\"k\":\"summary\",\"test\":\"%s\",\"body\":\"mxfp4_moe\","
                "\"mismatch\":%d,\"misuse_failed\":%u,\"misuse_checks\":%u,"
                "\"invalid_marks\":%u,\"runtime_error\":%d}\n",
                kTest, any_mismatch ? 1 : 0, misuse.failed, misuse.checks, invalid_marks,
                any_error ? 1 : 0);
    if (any_misuse) return 2;
    if (any_error || invalid_marks) return 3;
    if (any_mismatch) return 1;
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    bool self_test = false, run = false;
    vector<unsigned> m_list = kDefaultM;
    unsigned experts = kDefaultExperts;
    unsigned oracle_rows = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) self_test = true;
        else if (std::strcmp(argv[i], "--run-device") == 0) run = true;
        else if (std::strcmp(argv[i], "--m-list") == 0 && i + 1 < argc) {
            if (!parse_m_list(argv[++i], m_list)) { usage(argv[0]); return 4; }
        } else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            char *end = nullptr;
            unsigned long v = std::strtoul(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 6 || v > 512) { usage(argv[0]); return 4; }
            experts = unsigned(v);
        } else if (std::strcmp(argv[i], "--oracle-rows") == 0 && i + 1 < argc) {
            char *end = nullptr;
            unsigned long v = std::strtoul(argv[++i], &end, 10);
            if (!end || *end != '\0' || v > kMaxM) { usage(argv[0]); return 4; }
            oracle_rows = unsigned(v);
        } else { usage(argv[0]); return 4; }
    }
    if (self_test == run) { usage(argv[0]); return 4; }
    if (self_test) return self_test_moe() ? 0 : 1;
    return run_device(m_list, experts, oracle_rows);
}
