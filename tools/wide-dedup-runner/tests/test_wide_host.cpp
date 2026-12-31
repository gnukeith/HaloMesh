// Host fixtures and negative-control unit tests for HALO-46 wide-dedup runner.
#include "wide_host.hpp"

#include "packed.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace halo46;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const std::string& name) {
    if (ok) {
        g_pass++;
        std::printf("PASS %s\n", name.c_str());
    } else {
        g_fail++;
        std::printf("FAIL %s\n", name.c_str());
    }
}

static void test_sha256() {
    check(sha256_hex(std::string("")) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "sha256 empty");
    check(sha256_hex(std::string("abc")) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256 abc");
    check(sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "sha256 56-byte vector");
}

static void test_json() {
    std::string err;
    JsonValue v = parse_json("{\"a\":1,\"b\":[true,false,null,\"x\\n\"],\"c\":-2.5}", err);
    check(err.empty() && v.type == JsonValue::Type::Object, "json parse");
    const JsonValue* a = v.get("a");
    check(a && a->is_integer && a->uint_val == 1, "json integer");
    std::string dumped = dump_json(v, 0);
    JsonValue v2 = parse_json(dumped, err);
    check(err.empty() && dump_json(v2, 0) == dumped, "json roundtrip");
    parse_json("{\"a\":1,}", err);
    check(!err.empty(), "json rejects trailing comma");
    err.clear();
    parse_json("{\"a\":1,\"a\":2}", err);
    check(!err.empty(), "json rejects duplicate key");
    err.clear();
    parse_json("{\"a\":1} x", err);
    check(!err.empty(), "json rejects trailing data");
    check(json_escape("a\"b\\c\n") == "\"a\\\"b\\\\c\\n\"", "json escape");
}

static void test_prng() {
    SplitMix64 s(0x48414c4f3238ull);
    uint64_t a = s.next_u64(), b = s.next_u64();
    SplitMix64 t(0x48414c4f3238ull);
    check(a == t.next_u64() && b == t.next_u64(), "splitmix64 deterministic");
    check(hash4(1, 2, 3, 4) == hash4(1, 2, 3, 4), "hash4 deterministic");
    check(hash4(1, 2, 3, 4) != hash4(1, 2, 3, 5), "hash4 sensitive");
    float u = unit(0x80000000u);
    check(u == 0.0f, "unit zero");
    float umin = unit(0u);
    check(umin == -1.0f, "unit min");
}

static void test_router() {
    Geometry g = make_geometry("g-small");
    check(g.k == 1024 && g.hidden == 256 && g.experts == 16 && g.topk == 6, "g-small geometry");
    Geometry gr = make_geometry("g-real");
    check(gr.k == 5120 && gr.hidden == 768 && gr.experts == 384, "g-real geometry");
    check(make_geometry("bogus").k == 0, "unknown geometry rejected");

    for (const std::string& routing : routing_modes()) {
        for (uint32_t m : required_m_values()) {
            RouterFixture f = make_router_fixture(g, m, routing);
            bool ok = f.ok && f.ids.size() == size_t(m) * 6 && f.routes.size() == size_t(m) * 6;
            uint32_t hot0 = 0, hot1 = 0;
            for (uint32_t r = 0; r < m && ok; ++r) {
                bool distinct[16] = {};
                for (uint32_t s = 0; s < 6; ++s) {
                    uint32_t id = f.ids[size_t(r) * 6 + s];
                    if (id >= g.experts || distinct[id]) ok = false;
                    distinct[id] = true;
                }
                uint32_t ord = expert_order_model(f.ids.data() + size_t(r) * 6, g.experts, 6);
                if (ord == UINT32_MAX || ord != f.order[r]) ok = false;
                if (f.ids[size_t(r) * 6] == 0 || f.ids[size_t(r) * 6 + 1] == 0 ||
                    f.ids[size_t(r) * 6 + 2] == 0 || f.ids[size_t(r) * 6 + 3] == 0 ||
                    f.ids[size_t(r) * 6 + 4] == 0 || f.ids[size_t(r) * 6 + 5] == 0)
                    hot0++;
                for (uint32_t s = 0; s < 6; ++s)
                    if (f.ids[size_t(r) * 6 + s] == 1) hot1++;
                float total = 0.f;
                for (uint32_t s = 0; s < 6; ++s) total += f.raw[size_t(r) * 6 + s];
                for (uint32_t s = 0; s < 6; ++s) {
                    float want = (f.raw[size_t(r) * 6 + s] / (total + 1.e-20f)) * 1.5f;
                    uint32_t ua, ub;
                    std::memcpy(&ua, &f.routes[size_t(r) * 6 + s], 4);
                    std::memcpy(&ub, &want, 4);
                    if (ua != ub) ok = false;
                    if (!std::isfinite(f.routes[size_t(r) * 6 + s])) ok = false;
                }
            }
            if (routing == "hot") {
                ok = ok && hot0 == m && hot1 == m;
            }
            check(ok, "router fixture " + routing + " M=" + std::to_string(m));
        }
    }
    // Non-finite rejection in the host router model.
    std::vector<float> logits(16, 0.f), bias(16, 0.f);
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    RouteRow bad = route_row_model(logits.data(), bias.data(), 16);
    check(!bad.ok, "router model rejects NaN logits");
    logits[3] = 0.f;
    bias[4] = std::numeric_limits<float>::infinity();
    bad = route_row_model(logits.data(), bias.data(), 16);
    check(!bad.ok, "router model rejects inf bias");
    // Tie-break: equal scores choose lowest expert IDs 0..5.
    std::fill(logits.begin(), logits.end(), 0.f);
    std::fill(bias.begin(), bias.end(), 0.f);
    RouteRow tie = route_row_model(logits.data(), bias.data(), 16);
    bool tie_ok = tie.ok;
    for (uint32_t s = 0; s < 6; ++s)
        if (tie.ids[s] != s) tie_ok = false;
    check(tie_ok, "router model min-ID tie-break");
}

static void test_inputs_weights() {
    Geometry g = make_geometry("g-small");
    auto x1 = make_input_rows(g, 8);
    auto x2 = make_input_rows(g, 8);
    check(x1 == x2 && x1.size() == 8 * g.k, "input rows deterministic");
    bool finite = true;
    for (uint16_t b : x1)
        if ((b & 0x7f80) == 0x7f80) finite = false;
    check(finite, "input rows finite BF16");

    HostWeights w = make_host_weights(g, true);
    check(w.data[0][0].size() == 8192 * 16, "routed w1 data size");
    check(w.scales[0][0].size() == 8192, "routed w1 scales size");
    check(w.data[2][g.experts].size() == 8192 * 32, "shared w2 FP8 data size");
    check(w.scales[2][g.experts].size() == 256, "shared w2 scales size");
    check(w.u2_codes[0][0].size() == 512, "u2 codes size");
    check(w.u2_pages[0][0].size() == 8, "u2 pages size");
    check(w.u2_exceptions[0][0].size() == 256, "u2 exceptions size");
    check(w.u2_values[0][0].size() == 1 && w.u2_values[0][0][0] == 0x7d, "u2 values size");
    check(w.u2_lut.size() == 3 && w.u2_lut[0] == 0x86827D78u, "u2 lut");
    // Every routed scale in 120..134, every shared FP8 byte avoids NaN.
    bool scales_ok = true, fp8_ok = true;
    for (uint32_t mat = 0; mat < 3; ++mat) {
        for (uint32_t e = 0; e < g.experts; ++e)
            for (uint8_t s : w.scales[mat][e])
                if (s < 120 || s > 134) scales_ok = false;
        for (uint8_t b : w.data[mat][g.experts])
            if ((b & 0x7f) == 0x7f) fp8_ok = false;
    }
    check(scales_ok, "routed/shared scales in 120..134");
    check(fp8_ok, "shared FP8 bytes avoid E4M3 NaN");
    // U2 scale2 decoding never yields 255 and exercises the patch path.
    bool u2_ok = true;
    bool saw_patch = false;
    for (uint32_t mat = 0; mat < 3; ++mat) {
        for (uint32_t e = 0; e < g.experts; ++e) {
            hm_scales2 s{};
            s.codes = w.u2_codes[mat][e].data();
            s.lut = w.u2_lut[mat];
            s.pages = w.u2_pages[mat][e].data();
            s.exceptions = reinterpret_cast<const hm_exceptions*>(w.u2_exceptions[mat][e].data());
            s.values = w.u2_values[mat][e].data();
            uint32_t n = (mat == 2) ? g.k : g.hidden;
            uint32_t blocks = (mat == 2) ? g.hblocks() : g.kblocks();
            for (uint32_t i = 0; i < n * blocks; ++i) {
                uint8_t v = hm::scale2(s, i);
                if (v == 255) u2_ok = false;
                if (v == 0x7d && (i % 32) != 0) {
                    // raw lut byte 0x7d also appears for code 1; patch only at bit 0.
                }
                if ((i % 32) == 0 && (i % 1024) / 32 == 0 && v == 0x7d) saw_patch = true;
            }
        }
    }
    check(u2_ok && saw_patch, "u2 scale2 valid (never 255, patch path exercised)");
    check(weight_bytes_routed(g, 0, false) == 8192 * 17, "weight bytes raw routed");
    check(weight_bytes_shared(g, 0) == 8192 * 32 + 256, "weight bytes shared");
    check(host_weights_total_bytes(w) > 7 * 1024 * 1024 &&
              host_weights_total_bytes(w) < 9 * 1024 * 1024,
          "host weights total ~7.6 MB");
    // Determinism spot check: regenerate a small slice.
    HostWeights w2 = make_host_weights(g, true);
    check(w2.data[0][0] == w.data[0][0] && w2.u2_codes[1][5] == w.u2_codes[1][5],
          "weights deterministic");
}

static void test_csr() {
    Geometry g = make_geometry("g-small");
    RouterFixture f = make_router_fixture(g, 8, "hot");
    Csr c = make_csr(g, 8, f.ids);
    check(check_csr(c, g, 8, f.ids), "csr valid");
    check(c.offsets[g.experts] == 48 && c.jobs.size() == 48, "csr totals");
    check(c.counts[0] == 8 && c.counts[1] == 8, "csr hot counts");
    Csr bad = c;
    bad.jobs[0] ^= 1u;
    check(!check_csr(bad, g, 8, f.ids), "csr corrupted rejected");
}

static WideSchedule build_valid_schedule(const Geometry& g, const RouterFixture& f) {
    WideSchedule s;
    s.counts.assign(g.experts + 1, 0);
    s.jobs.assign(size_t(f.m) * 6, 0);
    s.order = f.order;
    s.jobs_total = f.m * 6;
    uint32_t run = 0;
    for (uint32_t e = 0; e < g.experts; ++e) {
        s.counts[e] = run;
        for (uint32_t j = 0; j < f.m * 6; ++j)
            if (f.ids[j] == e) s.jobs[run++] = j;
    }
    s.counts[g.experts] = run;
    for (uint32_t e = 0; e < g.experts; ++e) {
        uint32_t c = s.counts[e + 1] - s.counts[e];
        for (uint32_t k = 0; k < c; k += kSlabJobs) {
            WideSlab sl;
            sl.id = e;
            sl.begin = uint16_t(s.counts[e] + k);
            sl.count = uint16_t(std::min<uint32_t>(kSlabJobs, c - k));
            s.slabs.push_back(sl);
        }
    }
    s.count = uint32_t(s.slabs.size());
    return s;
}

static void test_schedule_validation() {
    Geometry g = make_geometry("g-small");
    RouterFixture f = make_router_fixture(g, 65, "hot");
    WideSchedule s = build_valid_schedule(g, f);
    ScheduleCheck c = validate_wide_schedule(s, g, 65, f.ids);
    check(c.ok && c.jobs_total_ok && c.order_ok && c.counts_ok && c.jobs_cover_ok &&
              c.jobs_ascending_ok && c.slabs_cover_ok && c.slabs_le_64_ok &&
              c.slab_count_le_438_ok && c.no_dummy_rows_ok && c.live_rows_ok,
          "schedule valid at M=65 hot");
    check(c.expert_counts[0] == 65 && c.expert_counts[1] == 65, "hot expert counts c_e=M");
    check(c.max_expert_slabs == 2 && c.slab_count == c.expected_slab_count, "hot slab splits");

    auto expect_fail = [&](WideSchedule bad, const std::string& name) {
        ScheduleCheck bc = validate_wide_schedule(bad, g, 65, f.ids);
        check(!bc.ok, name);
    };
    { WideSchedule b = s; b.jobs_total = 6 * 65 - 1; expect_fail(b, "schedule rejects wrong jobs_total"); }
    { WideSchedule b = s; b.order[0] ^= 1u; expect_fail(b, "schedule rejects order mismatch"); }
    { WideSchedule b = s; b.counts[2] += 1; expect_fail(b, "schedule rejects counts mismatch"); }
    { WideSchedule b = s; std::swap(b.jobs[0], b.jobs[1]); expect_fail(b, "schedule rejects unsorted jobs"); }
    { WideSchedule b = s; b.jobs[0] = b.jobs[1]; expect_fail(b, "schedule rejects duplicate job (dummy row)"); }
    { WideSchedule b = s; b.slabs[0].count = 65; expect_fail(b, "schedule rejects slab > 64"); }
    { WideSchedule b = s; b.slabs.pop_back(); b.count--; expect_fail(b, "schedule rejects missing slab"); }
    { WideSchedule b = s; b.count = 439; expect_fail(b, "schedule rejects slab count > 438"); }
    { WideSchedule b = s; b.slabs[0].id = 3; expect_fail(b, "schedule rejects slab expert id"); }
    // Parse round-trip: serialize the same layout the device kernel writes.
    std::vector<uint8_t> raw(kWideScheduleBytes, 0);
    auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(raw.data() + off, &v, 4); };
    wr32(0, s.count); wr32(4, s.jobs_total); wr32(8, s.long_count); wr32(12, 0xdeadbeefu);
    for (uint32_t i = 0; i < kMaxWideRows; ++i)
        wr32(16 + 4 * i, i < s.order.size() ? s.order[i] : 0);
    for (uint32_t i = 0; i <= kMaxWideExperts; ++i)
        wr32(2320 + 4 * i, i < s.counts.size() ? s.counts[i] : 0);
    for (uint32_t i = 0; i < kMaxWideRows * kTopK; ++i)
        wr32(3860 + 4 * i, i < s.jobs.size() ? s.jobs[i] : 0);
    for (uint32_t i = 0; i < s.slabs.size(); ++i) {
        size_t off = 17684 + 8 * i;
        std::memcpy(raw.data() + off, &s.slabs[i].id, 4);
        std::memcpy(raw.data() + off + 4, &s.slabs[i].begin, 2);
        std::memcpy(raw.data() + off + 6, &s.slabs[i].count, 2);
    }
    WideSchedule p = parse_wide_schedule(raw.data(), raw.size(), g, 65);
    bool slabs_eq = p.slabs.size() == kMaxWideSlabs && p.slabs.size() >= s.slabs.size();
    for (uint32_t i = 0; i < s.slabs.size() && slabs_eq; ++i)
        if (p.slabs[i].id != s.slabs[i].id || p.slabs[i].begin != s.slabs[i].begin ||
            p.slabs[i].count != s.slabs[i].count)
            slabs_eq = false;
    bool order_eq = p.order.size() == kMaxWideRows;
    for (size_t i = 0; i < s.order.size() && order_eq; ++i)
        if (p.order[i] != s.order[i]) order_eq = false;
    bool counts_eq = p.counts.size() == kMaxWideExperts + 1;
    for (size_t i = 0; i < s.counts.size() && counts_eq; ++i)
        if (p.counts[i] != s.counts[i]) counts_eq = false;
    bool jobs_eq = p.jobs.size() == size_t(kMaxWideRows) * kTopK;
    for (size_t i = 0; i < s.jobs.size() && jobs_eq; ++i)
        if (p.jobs[i] != s.jobs[i]) jobs_eq = false;
    check(p.count == s.count && p.jobs_total == s.jobs_total && order_eq &&
              counts_eq && jobs_eq && slabs_eq && p.reserved == 0xdeadbeefu,
          "schedule byte layout parse round-trip");
    ScheduleCheck pc = validate_wide_schedule(p, g, 65, f.ids);
    check(pc.ok, "parsed schedule validates");
}

static void test_comparisons() {
    // Output bit compare.
    uint32_t m = 3, k = 8;
    std::vector<float> a(m * k), b(m * k);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = float(i) * 0.5f;
        b[i] = a[i];
    }
    BitCompare eq = compare_f32_rows(a.data(), b.data(), m, k);
    check(eq.mismatch_total == 0 && eq.first_row == UINT32_MAX, "f32 identical compare");
    b[2 * k + 5] = std::nextafter(b[2 * k + 5], 10.0f);
    BitCompare ne = compare_f32_rows(a.data(), b.data(), m, k);
    check(ne.mismatch_total == 1 && ne.first_row == 2 && ne.first_col == 5 &&
              ne.first_bit >= 0 && ne.first_xor != 0,
          "f32 single-bit mismatch located");

    // Poisoned buffer negative controls: no-op and partial-row writes fail parity.
    std::vector<float> expected(m * k);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = float(i + 1);
    std::vector<float> poisoned(m * k, -12345.0f);
    BitCompare noop = compare_f32_rows(expected.data(), poisoned.data(), m, k);
    check(noop.mismatch_total == size_t(m) * k, "no-op output buffer fails parity");
    std::vector<float> partial_rows = poisoned;
    for (uint32_t r = 0; r < m - 1; ++r)
        for (uint32_t c = 0; c < k; ++c) partial_rows[r * k + c] = expected[r * k + c];
    BitCompare part = compare_f32_rows(expected.data(), partial_rows.data(), m, k);
    check(part.mismatch_total == k && part.first_row == m - 1 && part.first_col == 0,
          "partial-row output buffer fails parity");

    // U16 and byte compares.
    std::vector<uint16_t> ua = {1, 2, 3, 4}, ub = ua;
    check(compare_u16_vectors(ua, ub).mismatch_total == 0, "u16 identical");
    ub[2] = 7;
    BitCompare uc = compare_u16_vectors(ua, ub);
    check(uc.mismatch_total == 1 && uc.first_index == 2 && uc.first_xor == 4, "u16 mismatch");
    std::vector<uint8_t> ba = {1, 2, 3}, bb = {1, 2, 4};
    BitCompare bc = compare_bytes(ba.data(), bb.data(), 3);
    check(bc.mismatch_total == 1 && bc.first_index == 2 && bc.first_xor == 7, "byte mismatch");

    // Partial composition check.
    uint32_t mm = 2, kk = 4;
    std::vector<uint32_t> order = {0x00000120u, 0x00000543u}; // slot orders
    std::vector<uint16_t> partial_buf(size_t(7 * mm) * kk, 0);
    for (uint32_t r = 0; r < mm; ++r)
        for (uint32_t col = 0; col < kk; ++col) {
            for (uint32_t flat = 0; flat < 6; ++flat)
                partial_buf[(mm + r * 6 + flat) * kk + col] = hm::bf16(0.25f * float(flat + 1));
            partial_buf[r * kk + col] = hm::bf16(0.5f);
        }
    std::vector<float> yref(size_t(mm) * kk, 0.f);
    for (uint32_t r = 0; r < mm; ++r) {
        uint32_t ord = order[r];
        for (uint32_t col = 0; col < kk; ++col) {
            float sum = 0.f;
            uint32_t o = ord;
            for (uint32_t j = 0; j < 6; ++j, o >>= 3)
                sum += hm::expand(partial_buf[(mm + r * 6 + (o & 7)) * kk + col]);
            sum = sum + hm::expand(partial_buf[r * kk + col]);
            yref[r * kk + col] = sum;
        }
    }
    check(compose_partials_check(partial_buf.data(), order.data(), yref.data(), mm, kk).mismatch_total == 0,
          "partial composition matches reference output");
    partial_buf[(mm + 0) * kk + 1] = hm::bf16(9.0f);
    check(compose_partials_check(partial_buf.data(), order.data(), yref.data(), mm, kk).mismatch_total > 0,
          "corrupted partial detected by composition check");

    // Mid/input vs reference groups mapping.
    Geometry g = make_geometry("g-small");
    uint32_t mg = 2;
    RouterFixture f = make_router_fixture(g, mg, "uniform");
    std::vector<std::vector<uint8_t>> ref(mg);
    uint32_t kb = g.kblocks(), hb = g.hblocks();
    for (uint32_t r = 0; r < mg; ++r)
        ref[r].assign((size_t(kb) + 7 * hb) * kGroupBytes + 7 * 4, 0);
    std::vector<uint8_t> wide_mid(size_t(7 * mg) * hb * kGroupBytes, 0);
    std::vector<uint8_t> wide_input(size_t(mg) * kb * kGroupBytes, 0);
    // Fill deterministic bytes: shared row r, routed row m+flat maps to ref slot.
    for (uint32_t r = 0; r < mg; ++r) {
        for (uint32_t b = 0; b < kb; ++b)
            for (size_t o = 0; o < kGroupBytes; ++o) {
                uint8_t v = uint8_t(hash4(0x1111u, r, b, uint32_t(o)));
                wide_input[(size_t(r) * kb + b) * kGroupBytes + o] = v;
                ref[r][(size_t(b) * kGroupBytes) + o] = v;
            }
        for (uint32_t slot = 0; slot <= 6; ++slot) {
            uint32_t wide_row = (slot == 6) ? r : (mg + r * 6 + slot);
            for (uint32_t b = 0; b < hb; ++b)
                for (size_t o = 0; o < kGroupBytes; ++o) {
                    uint8_t v = uint8_t(hash4(0x2222u, r, slot * 64 + b, uint32_t(o)));
                    wide_mid[(size_t(wide_row) * hb + b) * kGroupBytes + o] = v;
                    ref[r][(size_t(kb) + size_t(slot) * hb + b) * kGroupBytes + o] = v;
                }
        }
    }
    check(compare_mid_vs_ref(wide_mid.data(), ref, g, mg).mismatch_total == 0, "mid mapping equal");
    check(compare_input_vs_ref(wide_input.data(), ref, g, mg).mismatch_total == 0, "input mapping equal");
    wide_mid[(size_t(mg + 1) * hb + 2) * kGroupBytes + 5] ^= 0x40;
    BitCompare midbad = compare_mid_vs_ref(wide_mid.data(), ref, g, mg);
    check(midbad.mismatch_total == 1 && midbad.first_row == 0 && midbad.first_col == 2,
          "mid mismatch located");
    wide_input[3] ^= 1;
    check(compare_input_vs_ref(wide_input.data(), ref, g, mg).mismatch_total == 1,
          "input mismatch located");
}

static void test_stats_schedule() {
    std::vector<double> v = {1, 2, 3, 4, 5};
    Stats s = compute_stats(v, 0x1234ull, 500);
    check(s.n == 5 && s.median == 3.0 && s.min == 1.0 && s.max == 5.0 && s.mean == 3.0 &&
              std::fabs(s.stdev - std::sqrt(2.5)) < 1e-12 && s.mad == 1.0,
          "stats basic");
    Stats s2 = compute_stats(v, 0x1234ull, 500);
    check(s.ci95_lo == s2.ci95_lo && s.ci95_hi == s2.ci95_hi, "bootstrap deterministic");
    check(s.ci95_lo <= s.median && s.median <= s.ci95_hi && s.ci95_lo <= s.ci95_hi,
          "bootstrap CI sane");
    std::vector<double> num = {2, 4, 6}, den = {1, 2, 3}, out;
    check(paired_ratios(num, den, out) && out[0] == 2.0 && out[1] == 2.0 && out[2] == 2.0,
          "paired ratios");
    std::vector<double> bad_den = {1, 0, 3};
    check(!paired_ratios(num, bad_den, out), "paired ratios reject zero denom");

    std::string err;
    for (uint32_t paths = 1; paths <= 3; ++paths) {
        for (uint32_t rounds : {10u, 12u, 18u, 24u}) {
            if (paths == 2 && rounds % 2) continue;
            if (paths == 3 && rounds % 6) continue;
            auto sched = make_round_schedule(rounds, paths, err);
            bool ok = err.empty() && sched.size() == rounds;
            for (uint32_t r = 0; r < rounds && ok; ++r) {
                if (sched[r].round != r || sched[r].order.size() != paths) ok = false;
                std::vector<int> seen(paths, 0);
                for (uint32_t x : sched[r].order) {
                    if (x >= paths || seen[x]) ok = false;
                    else seen[x] = 1;
                }
            }
            ScheduleBalance b = balance_schedule(sched, paths);
            if (paths == 1) {
                ok = ok && b.max_position_imbalance == 0 && b.max_pair_imbalance == 0;
            } else {
                ok = ok && b.max_position_imbalance == 0 && b.max_pair_imbalance == 0;
            }
            check(ok, "schedule balance paths=" + std::to_string(paths) +
                          " rounds=" + std::to_string(rounds));
        }
    }
    err.clear();
    check(make_round_schedule(9, 3, err).empty() && !err.empty(), "rounds < 10 rejected");
    err.clear();
    check(make_round_schedule(12, 4, err).empty() && !err.empty(), "path_count > 3 rejected");
    err.clear();
    check(make_round_schedule(10, 3, err).empty() && !err.empty(), "3-path rounds % 6 rejected");
    err.clear();
    check(make_round_schedule(11, 2, err).empty() && !err.empty(), "2-path odd rounds rejected");
}

static void test_contracts() {
    // Wide scratch contract (G-real exact values from the Akame spec).
    Geometry gr = make_geometry("g-real");
    check(wide_scratch_formula(2, gr.k, gr.hidden, gr.experts, 6) == 209168, "scratch m=2 exact");
    check(wide_scratch_formula(64, gr.k, gr.hidden, gr.experts, 6) == 6036176, "scratch m=64 exact");
    check(wide_scratch_formula(65, gr.k, gr.hidden, gr.experts, 6) == 6130160, "scratch m=65 exact");
    check(wide_scratch_formula(576, gr.k, gr.hidden, gr.experts, 6) == 54155984, "scratch m=576 exact");
    check(wide_scratch_formula(0, gr.k, gr.hidden, gr.experts, 6) == 0, "scratch m=0 rejected");
    check(wide_scratch_formula(1, gr.k, gr.hidden, gr.experts, 6) == 0, "scratch m=1 rejected");
    check(wide_scratch_formula(577, gr.k, gr.hidden, gr.experts, 6) == 0, "scratch m=577 rejected");
    check(wide_scratch_formula(8, gr.k, gr.hidden, gr.experts, 5) == 0, "scratch topk=5 rejected");
    check(wide_scratch_formula(8, gr.k, gr.hidden, 385, 6) == 0, "scratch experts=385 rejected");
    check(wide_scratch_formula(8, gr.k, gr.hidden, 5, 6) == 0, "scratch experts=5 rejected");
    check(wide_scratch_formula(8, 1000, gr.hidden, gr.experts, 6) == 0, "scratch bad k rejected");
    check(wide_scratch_formula(8, gr.k, 1000, gr.experts, 6) == 0, "scratch bad hidden rejected");
    Geometry gs = make_geometry("g-small");
    check(wide_scratch_formula(576, gs.k, gs.hidden, gs.experts, 6) == 11725520,
          "scratch g-small m=576 exact");
    // Grouped scratch formula spot check.
    check(grouped_scratch_formula(65, gs.k, gs.hidden, gs.experts) > 0, "grouped scratch positive");
    check(grouped_scratch_formula(65, gs.k, gs.hidden, 5) == 0, "grouped scratch invalid");
    check(expert_rows_for_grouped(65, 16) == 32, "grouped rows M=65 E=16");

    // Bandwidth model.
    RouterFixture f = make_router_fixture(gs, 8, "uniform");
    Csr c = make_csr(gs, 8, f.ids);
    uint32_t active = 0;
    for (uint32_t e = 0; e < gs.experts; ++e)
        if (c.counts[e] > 0) active++;
    BandwidthModel bw = bandwidth_model(gs, 8, "wide", c.counts, f.ids, false);
    uint64_t routed_per = 0, shared_total = 0;
    for (uint32_t mat = 0; mat < 3; ++mat) {
        routed_per += weight_bytes_routed(gs, mat, false);
        shared_total += weight_bytes_shared(gs, mat);
    }
    check(bw.weights_bytes == uint64_t(active) * routed_per + shared_total,
          "bandwidth wide weights model");
    BandwidthModel bm1 = bandwidth_model(gs, 8, "m1_serial", c.counts, f.ids, false);
    check(bm1.weights_bytes == 8 * (6 * routed_per + shared_total), "bandwidth m1 weights model");
    check(bw.x_bytes == 8 * gs.k * 2 && bw.y_bytes == 8 * gs.k * 4 &&
              bw.total_bytes == bw.weights_bytes + bw.x_bytes + bw.y_bytes,
          "bandwidth x/y totals");
    check(std::fabs(gbps_from_bytes(1000000000ull, 10.0) - 100.0) < 1e-9, "gbps formula");
    check(gbps_from_bytes(100, 0.0) == 0.0, "gbps zero ms guarded");

    // Memory budget: explicit conservative peak.
    MemoryBudget mb = compute_memory_budget(gs, 576, true);
    check(mb.wide_scratch_bytes == 11725520, "memory budget wide scratch");
    check(mb.total_peak_bytes > (1ull << 30) && mb.total_peak_bytes < 2ull * (1ull << 30),
          "memory budget g-small ~1.1 GiB");
    MemoryBudget mbr = compute_memory_budget(gr, 576, true);
    check(mbr.host_weights_bytes > 2400000000ull && mbr.host_weights_bytes < 2600000000ull,
          "memory budget g-real weights ~2.45 GB");
    check(mbr.total_peak_bytes > 5ull * (1ull << 30) && mbr.total_peak_bytes < 8ull * (1ull << 30),
          "memory budget g-real ~6 GiB");

    // Status / exit-code contract: parity_fail beats incomplete; dry-run is 2.
    StatusFlags fl;
    fl.dry_run = true;
    fl.parity_fail = true;
    check(decide_overall(fl) == OverallStatus::NotRun && exit_code_for(decide_overall(fl)) == 2,
          "dry_run not_run exit 2 wins");
    fl = StatusFlags{};
    fl.wrong_arch_or_usage = true;
    check(exit_code_for(decide_overall(fl)) == 2, "wrong arch exit 2");
    fl = StatusFlags{};
    fl.hip_error = true;
    fl.parity_fail = true;
    fl.incomplete = true;
    check(decide_overall(fl) == OverallStatus::HipError && exit_code_for(decide_overall(fl)) == 5,
          "hip_error beats parity_fail/incomplete");
    fl = StatusFlags{};
    fl.parity_fail = true;
    fl.incomplete = true;
    fl.timings_ok = false;
    check(decide_overall(fl) == OverallStatus::ParityFail && exit_code_for(decide_overall(fl)) == 4,
          "parity_fail beats incomplete (exit 4 > 3)");
    fl = StatusFlags{};
    fl.incomplete = true;
    check(decide_overall(fl) == OverallStatus::Incomplete && exit_code_for(decide_overall(fl)) == 3,
          "incomplete exit 3");
    fl = StatusFlags{};
    fl.verify_only = true;
    check(exit_code_for(decide_overall(fl)) == 3, "verify_only incomplete exit 3");
    fl = StatusFlags{};
    fl.timings_ok = false;
    check(exit_code_for(decide_overall(fl)) == 3, "timings incomplete exit 3");
    fl = StatusFlags{};
    check(decide_overall(fl) == OverallStatus::MeasuredSuccess &&
              exit_code_for(decide_overall(fl)) == 0,
          "measured_success exit 0");

    // Pinned table completeness.
    check(pinned_sources().size() == 15, "15 pinned sources");
    check(std::string(pinned_sources()[0].sha256) ==
              "edb3ec953c3e9ef9e1271f258f5457bcc4b7522f49d96c196e12abfd625d369d",
          "dedup_wide.hip pin");
    check(required_m_values().size() == 11 && routing_modes().size() == 2 &&
              format_names().size() == 2,
          "fixed M/routing/format tables");
}

int main() {
    std::printf("== HALO-46 wide-dedup host fixtures ==\n");
    test_sha256();
    test_json();
    test_prng();
    test_router();
    test_inputs_weights();
    test_csr();
    test_schedule_validation();
    test_comparisons();
    test_stats_schedule();
    test_contracts();
    std::printf("HOST FIXTURES SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
