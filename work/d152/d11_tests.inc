namespace d11 {

int g_tests = 0;
int g_fail = 0;

void check(bool ok, const char* name, const std::string& detail = "") {
    ++g_tests;
    std::printf("%s %-52s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    if (!ok) ++g_fail;
}

std::string hexbits(float x) {
    char b[32];
    std::snprintf(b, sizeof(b), "0x%08x", fbits(x));
    return b;
}

u32 bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    u32 d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (fbits(a[i]) != fbits(b[i])) ++d;
    return d;
}

bool payload_equal_fresh(const SchedulePayload& p, const u32* masks, u32 G,
                         const u16* counts, const u8* glists, const u8* order) {
    if (p.G != G || p.masks.size() != G) return false;
    for (u32 g = 0u; g < G; ++g)
        if (p.masks[g] != masks[g]) return false;
    for (u32 j = 0u; j < 32u; ++j) {
        if (p.counts[j] != counts[j]) return false;
        if (std::memcmp(p.glists.data() + size_t(j) * G,
                        glists + size_t(j) * G, counts[j]) != 0)
            return false;
    }
    return std::memcmp(p.order.data(), order, 16u) == 0;
}

void fill_mid_pattern(const Expert& e, std::vector<float>& mid, u32 row,
                      const std::vector<u32>& masks, u64 seed) {
    Rng rng(seed);
    if (mid.size() < size_t(row + 1u) * e.K)
        mid.resize(size_t(row + 1u) * e.K, 0.0f);
    for (size_t k = 0u; k < e.K; ++k)
        mid[size_t(row) * e.K + k] = 0.0f;
    for (u32 g = 0u; g < e.G; ++g) {
        for (u32 j = 0u; j < 32u; ++j) {
            if ((masks[g] & (1u << j)) == 0u) continue;
            const u32 choice = rng.below(5u);
            const float v = (choice == 0u) ? 0.25f
                            : (choice == 1u) ? 0.5f
                            : (choice == 2u) ? 1.0f
                            : (choice == 3u) ? 2.0f
                                             : 3.0f;
            mid[size_t(row) * e.K + (g << 5u) + j] = v;
        }
    }
}

void fill_mid_diffmag(const Expert& e, std::vector<float>& mid, u32 row,
                      const std::vector<u32>& masks, u64 seed) {
    Rng rng(seed);
    if (mid.size() < size_t(row + 1u) * e.K)
        mid.resize(size_t(row + 1u) * e.K, 0.0f);
    for (size_t k = 0u; k < e.K; ++k)
        mid[size_t(row) * e.K + k] = 0.0f;
    for (u32 g = 0u; g < e.G; ++g) {
        for (u32 j = 0u; j < 32u; ++j) {
            if ((masks[g] & (1u << j)) == 0u) continue;
            const u32 choice = rng.below(5u);
            const float v = (choice == 0u) ? 4.0f
                            : (choice == 1u) ? 6.0f
                            : (choice == 2u) ? 8.0f
                            : (choice == 3u) ? 12.0f
                                             : 16.0f;
            mid[size_t(row) * e.K + (g << 5u) + j] = v;
        }
    }
}

bool verify_entry_methods(const Expert& e, const std::vector<float>& mid,
                          const u32* rows, u32 C, const char* tag,
                          bool check_weight_block = true) {
    const u32 N = e.N, G = e.G;
    u32 maxrow = 0u;
    for (u32 t = 0u; t < C; ++t) maxrow = std::max(maxrow, rows[t]);
    const size_t out_n = size_t(maxrow + 1u) * N;
    std::vector<float> canon(out_n, 0.0f), tmp(out_n, 0.0f);
    std::vector<u32> masks(G, 0u);
    const u32 ec = consume_entry<kModeDense, 0u>(
        e, mid.data(), rows, C, nullptr, nullptr, nullptr, canon.data());
    u32 bad = 0u;
    auto compare = [&](const char* name, u32 err) {
        if (err != ec) ++bad;
        for (u32 t = 0u; t < C; ++t)
            for (u32 n = 0u; n < N; ++n)
                if (fbits(tmp[size_t(rows[t]) * N + n]) !=
                    fbits(canon[size_t(rows[t]) * N + n]))
                    ++bad;
        (void)name;
    };

    compute_masks(e, mid.data(), rows, C, masks.data());
    SchedulePayload ws;
    ws.resize(G);
    std::memcpy(ws.masks.data(), masks.data(), size_t(G) * 4u);
    materialize_lists(ws.masks.data(), G, ws.counts.data(), ws.glists.data(),
                      ws.order.data());
    compare("baseline",
            consume_entry<kModeGlist, 0u>(e, mid.data(), rows, C, &ws, nullptr,
                                          nullptr, tmp.data()));

    UserCache cache(G, 4u);
    CacheResult cr = cache.get_or_build(0u, 0u, masks.data());
    compare("cache_cold", consume_entry<kModeGlist, 0u>(
                              e, mid.data(), rows, C, cr.payload, nullptr,
                              nullptr, tmp.data()));
    if (!cr.payload ||
        !payload_equal_fresh(*cr.payload, masks.data(), G, ws.counts.data(),
                             ws.glists.data(), ws.order.data()))
        ++bad;
    CacheResult cr2 = cache.get_or_build(0u, 0u, masks.data());
    compare("cache_hit", consume_entry<kModeGlist, 0u>(
                             e, mid.data(), rows, C, cr2.payload, nullptr,
                             nullptr, tmp.data()));
    if (!cr2.full_hit) ++bad;

    BlockedNM nm;
    nm.build(masks.data(), G);
    for (u32 j = 0u; j < 32u; ++j) {
        for (u32 wi = 0u; wi < nm.words; ++wi) {
            const u32 base = wi * 64u;
            for (u32 b = 0u; b < 64u; ++b)
                if (base + b >= G && ((nm.bits[j][wi] >> b) & 1ull) != 0ull)
                    ++bad;
        }
    }
    compare("bgm32", consume_entry<kModeBlockGM, 32u>(
                         e, mid.data(), rows, C, nullptr, masks.data(), &nm,
                         tmp.data()));
    compare("bgm64", consume_entry<kModeBlockGM, 64u>(
                         e, mid.data(), rows, C, nullptr, masks.data(), &nm,
                         tmp.data()));
    compare("bgm128", consume_entry<kModeBlockGM, 128u>(
                          e, mid.data(), rows, C, nullptr, masks.data(), &nm,
                          tmp.data()));
    compare("bnm32", consume_entry<kModeBlockNM, 32u>(
                         e, mid.data(), rows, C, nullptr, nullptr, &nm,
                         tmp.data()));
    compare("bnm64", consume_entry<kModeBlockNM, 64u>(
                         e, mid.data(), rows, C, nullptr, nullptr, &nm,
                         tmp.data()));
    compare("bnm128", consume_entry<kModeBlockNM, 128u>(
                          e, mid.data(), rows, C, nullptr, nullptr, &nm,
                          tmp.data()));
    if (check_weight_block) {
        compare("wb32", consume_entry<kModeWeightBlock, 32u>(
                            e, mid.data(), rows, C, nullptr, masks.data(),
                            &nm, tmp.data()));
        compare("wb64", consume_entry<kModeWeightBlock, 64u>(
                            e, mid.data(), rows, C, nullptr, masks.data(),
                            &nm, tmp.data()));
        compare("wb128", consume_entry<kModeWeightBlock, 128u>(
                             e, mid.data(), rows, C, nullptr, masks.data(),
                             &nm, tmp.data()));
    }
    std::vector<u32> pm(G, 0u);
    producer_emit_masks(e, mid.data(), rows, C, pm.data());
    if (pm != masks) ++bad;
    if (bad != 0u) {
        std::printf("FAIL verify %s bad=%u G=%u C=%u\n", tag, bad, G, C);
        ++g_fail;
    }
    return bad == 0u;
}

void test_weight_table_and_metadata() {
    // Exhaustive 4096 (scale, nibble) decode checks against the canonical formula.
    u32 diffs = 0u;
    for (u32 sc = 0u; sc < 256u; ++sc) {
        for (u32 nib = 0u; nib < 16u; ++nib) {
            const float expect = weight_from_panel(u8(nib), u8(sc));
            if (fbits(g_wt.v[sc][nib]) != fbits(expect)) ++diffs;
        }
    }
    check(diffs == 0u, "weight_table_4096_pairs", "diffs=" + std::to_string(diffs));
    const float maxw = bitsf(0x7F7Fu << 16u);
    const u8 f = safe_min_exp_field_from_floor(
        f32_floor_log2_nonzero_bits(fbits(maxw) & 0x7FFFFFFFu));
    check(f == 1u, "safe_field_max_weight", "field=" + std::to_string(f));
    const float minw = weight_from_panel(9u, 0u);
    const u8 f2 = safe_min_exp_field_from_floor(
        f32_floor_log2_nonzero_bits(fbits(minw) & 0x7FFFFFFFu));
    check(f2 == 155u, "safe_field_scale0_nibble9", "field=" + std::to_string(f2) +
                                                     " w=" + hexbits(minw));
}

void test_builder_fixture() {
    Expert e = alloc_expert(128u, 96u);
    e.force_mask.assign(e.G, 0u);
    e.safe_min_exp.assign(size_t(e.G) * 32u, 1u);
    e.force_mask[2] = (1u << 2u);
    const int32_t ids[8] = {0, 1, 0, 2, 0, 3, 0, 1};
    CompactRouteTable table;
    u32 U = 0u;
    const u32 rerr = compact_route(ids, 4u, 2u, 4u, table, U);
    check(rerr == kErrNone && U == 4u, "route_compact_fixture",
          "err=" + std::to_string(rerr) + " U=" + std::to_string(U));
    const RouteEntry& en = table.entries[0];
    check(en.expert_id == 0u && en.token_mask == 0xFu,
          "route_entry0_mask");
    u32 rows[4];
    const u32 C = entry_active_rows(en, 2u, rows);
    check(C == 4u && rows[0] == 0u && rows[1] == 2u && rows[2] == 4u &&
              rows[3] == 6u,
          "route_entry0_rows");
    const u32 K = e.K;
    std::vector<float> mid(size_t(8u) * K, 0.0f);
    mid[0u * K + 0u] = 0.5f;
    mid[0u * K + 1u] = -0.0f;
    mid[2u * K + 1u] = 1.0f;
    mid[0u * K + 32u] = 2.0f;
    mid[2u * K + 33u] = bitsf(0x00000001u);
    mid[0u * K + 67u] = bitsf(0x7FC00000u);
    u32 masks[3] = {0u, 0u, 0u};
    compute_masks(e, mid.data(), rows, C, masks);
    const u32 expect_masks[3] = {
        (1u << 0u) | (1u << 1u) | (1u << 3u),
        (1u << 0u) | (1u << 1u) | (1u << 3u),
        (1u << 1u) | (1u << 2u) | (1u << 3u),
    };
    bool mok = true;
    for (u32 g = 0u; g < 3u; ++g) mok &= (masks[g] == expect_masks[g]);
    check(mok, "builder_fixture_masks",
          "m0=" + std::to_string(masks[0]) + " m1=" + std::to_string(masks[1]) +
              " m2=" + std::to_string(masks[2]));
    std::vector<u16> counts(32u, 0u);
    std::vector<u8> glists(32u * 3u, 0u);
    u8 order[16];
    std::memset(order, 0, sizeof(order));
    materialize_lists(masks, 3u, counts.data(), glists.data(), order);
    bool lok = (counts[0] == 2u && counts[1] == 3u && counts[2] == 1u &&
                counts[3] == 3u);
    lok &= (glists[1u * 3u + 0u] == 0u && glists[1u * 3u + 1u] == 1u &&
            glists[1u * 3u + 2u] == 2u);
    lok &= (glists[0u * 3u + 0u] == 0u && glists[0u * 3u + 1u] == 1u);
    lok &= (glists[2u * 3u + 0u] == 2u);
    lok &= (glists[3u * 3u + 0u] == 0u && glists[3u * 3u + 1u] == 1u &&
            glists[3u * 3u + 2u] == 2u);
    check(lok, "builder_fixture_counts_glists");
    u32 seen = 0u;
    for (u32 s = 0u; s < 16u; ++s) {
        if (order[s] < 16u) {
            if (((seen >> order[s]) & 1u) != 0u) seen = 0xFFFFFFFFu;
            seen |= (1u << order[s]);
        }
    }
    check(seen == 0xFFFFu, "builder_fixture_order_permutation");
    u32 wave_work[8];
    for (u32 w = 0u; w < 8u; ++w) {
        const u32 j0 = order[w * 2u];
        const u32 j1 = order[w * 2u + 1u];
        wave_work[w] = u32(counts[j0]) + u32(counts[j0 + 16u]) +
                       u32(counts[j1]) + u32(counts[j1 + 16u]);
    }
    u32 wmin = wave_work[0], wmax = wave_work[0];
    for (u32 w = 1u; w < 8u; ++w) {
        wmin = std::min(wmin, wave_work[w]);
        wmax = std::max(wmax, wave_work[w]);
    }
    check(wmax - wmin <= 4u, "builder_fixture_wave_balance",
          "range=" + std::to_string(wmax - wmin));
}

void test_parity_fuzz() {
    u32 total = 0u, bad = 0u;
    for (u32 G = 1u; G <= 5u; ++G) {
        for (u32 it = 0u; it < 10u; ++it) {
            const bool special = ((G + it) % 3u == 0u);
            Expert e = make_random_expert(128u, G * 32u,
                                          0xD11F0000ull + G * 1000u + it, special);
            const u32 C = 1u + (it % 4u);
            std::vector<float> mid(size_t(C) * e.K, 0.0f);
            Rng rng(0xD11A0000ull + G * 7000u + it);
            for (u32 t = 0u; t < C; ++t) {
                for (u32 k = 0u; k < e.K; ++k) {
                    const u64 r = rng.next();
                    const u32 sel = u32(r & 15ull);
                    float v;
                    if (sel < 5u) v = 0.0f;
                    else if (sel == 5u) v = -0.0f;
                    else if (sel == 6u) v = bitsf(0x00000001u + (sel == 6u ? 0u : 1u));
                    else if (sel == 7u) v = bitsf(0x7F800000u);
                    else if (sel == 8u) v = bitsf(0x7FC00000u);
                    else {
                        const u32 ef = 110u + u32((r >> 8) & 31ull);
                        const u32 mant = u32((r >> 16) & 0x7FFFFFull);
                        v = bitsf((ef << 23u) | mant);
                    }
                    mid[size_t(t) * e.K + k] = v;
                }
            }
            const u32 rows[4] = {0u, 1u, 2u, 3u};
            if (!verify_entry_methods(e, mid, rows, C, "fuzz", true)) ++bad;
            ++total;
        }
    }
    // Full G=75 geometry parity on one synthetic case.
    {
        Expert e = make_random_expert(128u, 2400u, 0xD1175001ull, false);
        std::vector<float> mid(size_t(1u) * e.K, 0.0f);
        Rng rng(0xD1175002ull);
        for (u32 k = 0u; k < e.K; ++k)
            mid[k] = (rng.below(2u) == 0u) ? 0.0f
                                            : 0.25f + float(rng.below(8u));
        const u32 rows[1] = {0u};
        if (!verify_entry_methods(e, mid, rows, 1u, "G75", true)) ++bad;
        ++total;
    }
    check(bad == 0u, "parity_fuzz_all_methods",
          "cases=" + std::to_string(total) + " bad=" + std::to_string(bad));
}

struct CacheHarness {
    u32 rows[1] = {0u};
    u32 C = 1u;
    SchedulePayload* call(UserCache& cache, const Expert& e, u32 layer,
                          u32 expert, const std::vector<float>& mid, u32* err,
                          std::vector<float>& out, bool* was_full = nullptr) {
        std::vector<u32> masks(e.G, 0u);
        compute_masks(e, mid.data(), rows, C, masks.data());
        CacheResult r = cache.get_or_build(layer, expert, masks.data());
        if (was_full) *was_full = r.full_hit;
        out.assign(size_t(e.N), 0.0f);
        *err = consume_entry<kModeGlist, 0u>(e, mid.data(), rows, C, r.payload,
                                            nullptr, nullptr, out.data());
        return r.payload;
    }
    std::vector<float> canonical(const Expert& e, const std::vector<float>& mid,
                                 u32& err) const {
        std::vector<float> out(size_t(e.N), 0.0f);
        err = consume_entry<kModeDense, 0u>(e, mid.data(), rows, C, nullptr,
                                            nullptr, nullptr, out.data());
        return out;
    }
};

Expert make_signed_zero_witness_expert() {
    Expert e = alloc_expert(128u, 64u);
    for (u32 n = 0u; n < e.N; ++n) {
        e.scales[size_t(0u) * e.N + n] = 0u;
        e.scales[size_t(1u) * e.N + n] = 127u;
        for (u32 j = 0u; j < 32u; ++j) {
            expert_set_nibble(e, n, 0u, j, 9u);  // -0.5 -> -2^-128
            expert_set_nibble(e, n, 1u, j, 2u);  // +1.0
        }
    }
    finalize_expert_metadata(e);
    return e;
}

void test_cache_lifecycle() {
    Expert e = make_random_expert(128u, 256u, 0xD11C0001ull, false);
    const u32 G = e.G;
    UserCache cache(G, 8u);
    CacheHarness h;

    std::vector<u32> base_masks(G, 0u);
    Rng rng(0xD11C0002ull);
    for (u32 g = 0u; g < G; ++g) base_masks[g] = u32(rng.next() & 0xFFFFFFFFu);
    std::vector<float> mid_base(size_t(e.K), 0.0f);
    fill_mid_pattern(e, mid_base, 0u, base_masks, 0xD11C0003ull);
    std::vector<float> out, out2;
    u32 err = 0u;
    std::vector<float> canon = h.canonical(e, mid_base, err);
    SchedulePayload* p0 = h.call(cache, e, 0u, 0u, mid_base, &err, out);
    check(p0 != nullptr && bit_diffs(out, canon) == 0u, "cache_cold_miss_exact",
          "misses=" + std::to_string(cache.stats.misses));
    check(cache.stats.misses == 1u && cache.stats.full_hits == 0u,
          "cache_cold_stats");

    // Exact repeat.
    bool full = false;
    SchedulePayload* p1 = h.call(cache, e, 0u, 0u, mid_base, &err, out2, &full);
    check(full && p1 == p0 && bit_diffs(out2, canon) == 0u,
          "cache_exact_repeat_full_hit");

    // Constant masks, different magnitudes: must hit and recompute live values.
    std::vector<float> mid_mag;
    fill_mid_diffmag(e, mid_mag, 0u, base_masks, 0xD11C0004ull);
    std::vector<float> canon_mag = h.canonical(e, mid_mag, err);
    SchedulePayload* p2 = h.call(cache, e, 0u, 0u, mid_mag, &err, out2, &full);
    check(full && p2 == p0 && bit_diffs(out2, canon_mag) == 0u &&
              bit_diffs(out2, out) != 0u,
          "cache_constant_mask_diff_magnitude_live_values",
          "outdiff=" + std::to_string(bit_diffs(out2, out)));

    // Partial repeat groups: toggle 8 neurons at one group, reuse other 24.
    std::vector<u32> partial_masks = base_masks;
    const u32 toggle_neurons = 0x000000FFu;
    partial_masks[1] ^= toggle_neurons;
    std::vector<float> mid_partial(size_t(e.K), 0.0f);
    fill_mid_pattern(e, mid_partial, 0u, partial_masks, 0xD11C0005ull);
    std::vector<u32> pm(G, 0u);
    compute_masks(e, mid_partial.data(), h.rows, h.C, pm.data());
    std::vector<float> canon_partial = h.canonical(e, mid_partial, err);
    const u64 hits_before = cache.stats.partial_hits;
    const u64 ch_before = cache.stats.changed_neurons;
    SchedulePayload* p3 = h.call(cache, e, 0u, 0u, mid_partial, &err, out2);
    const bool partial_ok = cache.stats.partial_hits == hits_before + 1u &&
                            cache.stats.changed_neurons == ch_before + 8ull;
    check(partial_ok && p3 != nullptr && p3 != p0 &&
              bit_diffs(out2, canon_partial) == 0u,
          "cache_partial_repeat_groups_8_neurons");
    {
        SchedulePayload fresh;
        fresh.resize(G);
        std::memcpy(fresh.masks.data(), pm.data(), size_t(G) * 4u);
        materialize_lists(fresh.masks.data(), G, fresh.counts.data(),
                          fresh.glists.data(), fresh.order.data());
        bool eq = p3 && payload_equal_fresh(*p3, pm.data(), G,
                                            fresh.counts.data(),
                                            fresh.glists.data(),
                                            fresh.order.data());
        check(eq, "cache_partial_schedule_matches_fresh");
        // Unchanged neuron rows must have been copied from the old payload.
        bool rows_ok = true;
        for (u32 j = 8u; j < 32u; ++j) {
            if (p3->counts[j] != p0->counts[j] ||
                std::memcmp(p3->glists.data() + size_t(j) * G,
                            p0->glists.data() + size_t(j) * G, G) != 0)
                rows_ok = false;
        }
        check(rows_ok, "cache_partial_unchanged_rows_copied");
    }

    // All masks change: all 32 neurons differ from previous effective masks.
    std::vector<u32> all_masks = partial_masks;
    for (u32 j = 0u; j < 32u; ++j) all_masks[j % G] ^= (1u << j);
    std::vector<float> mid_all(size_t(e.K), 0.0f);
    fill_mid_pattern(e, mid_all, 0u, all_masks, 0xD11C0006ull);
    std::vector<float> canon_all = h.canonical(e, mid_all, err);
    const u64 ch_before_all = cache.stats.changed_neurons;
    SchedulePayload* p4 = h.call(cache, e, 0u, 0u, mid_all, &err, out2);
    check(p4 != nullptr && bit_diffs(out2, canon_all) == 0u &&
              cache.stats.changed_neurons >= ch_before_all + 32ull,
          "cache_all_masks_change_exact");

    // Key miss and direct-mapped collision eviction.
    const u64 misses_before = cache.stats.misses;
    SchedulePayload* p5 = h.call(cache, e, 7u, 3u, mid_base, &err, out2);
    check(p5 != nullptr && cache.stats.misses == misses_before + 1u &&
              bit_diffs(out2, canon) == 0u,
          "cache_new_key_miss_exact");
    u32 collide_expert = 0u;
    const u32 b0 = cache.bucket_index(7u, 3u);
    for (u32 ex = 4u; ex < 500u; ++ex)
        if (cache.bucket_index(7u, ex) == b0) {
            collide_expert = ex;
            break;
        }
    const u64 ev_before = cache.stats.evictions;
    SchedulePayload* pc = h.call(cache, e, 7u, collide_expert, mid_mag, &err,
                                 out2);
    check(pc != nullptr && cache.stats.evictions == ev_before + 1u &&
              bit_diffs(out2, canon_mag) == 0u,
          "cache_bucket_collision_eviction_exact",
          "expert=" + std::to_string(collide_expert));
    full = false;
    (void)h.call(cache, e, 7u, 3u, mid_base, &err, out2, &full);
    check(!full, "cache_evicted_key_misses_again");

    // Invalidation semantics.
    (void)h.call(cache, e, 2u, 1u, mid_base, &err, out2, &full);
    cache.invalidate_layer(9u);
    (void)h.call(cache, e, 2u, 1u, mid_base, &err, out2, &full);
    check(full, "cache_invalidate_other_layer_keeps_entry");
    cache.invalidate_layer(2u);
    (void)h.call(cache, e, 2u, 1u, mid_base, &err, out2, &full);
    check(!full && bit_diffs(out2, canon) == 0u,
          "cache_invalidate_layer_misses_exact");
    cache.invalidate_all();
    (void)h.call(cache, e, 2u, 1u, mid_base, &err, out2, &full);
    check(!full, "cache_invalidate_all_misses");

    // Cancellation at every stage must not expose or corrupt staging.
    for (int si = 1; si <= 4; ++si) {
        UserCache cg(G, 4u);
        CacheHarness hc;
        std::vector<float> o, oc;
        u32 e1 = 0u, e2 = 0u;
        SchedulePayload* oldp = hc.call(cg, e, 0u, 0u, mid_base, &e1, o);
        const u64 old_hash = payload_hash(*oldp);
        std::vector<u32> nm(G, 0u);
        compute_masks(e, mid_partial.data(), hc.rows, hc.C, nm.data());
        CacheResult cr = cg.get_or_build(0u, 0u, nm.data(), CancelStage(si));
        bool intact = cr.cancelled && cr.payload == nullptr;
        bool full_after = false;
        SchedulePayload* old_again =
            hc.call(cg, e, 0u, 0u, mid_base, &e1, oc, &full_after);
        intact &= full_after && old_again == oldp &&
                  payload_hash(*oldp) == old_hash &&
                  bit_diffs(oc, canon) == 0u;
        // Now commit the pending partial state.
        std::vector<float> on;
        SchedulePayload* newp = hc.call(cg, e, 0u, 0u, mid_partial, &e2, on);
        intact &= newp != nullptr && bit_diffs(on, canon_partial) == 0u &&
                  cg.stats.cancelled == 1u;
        check(intact, ("cache_cancel_stage_" + std::to_string(si)).c_str());
    }
    // Cancel on a key miss preserves the old key in the same bucket.
    {
        UserCache cg(G, 1u);
        CacheHarness hc;
        std::vector<float> o, oc;
        u32 e1 = 0u;
        SchedulePayload* oldp = hc.call(cg, e, 0u, 0u, mid_base, &e1, o);
        const u64 old_hash = payload_hash(*oldp);
        std::vector<u32> nm(G, 0u);
        compute_masks(e, mid_partial.data(), hc.rows, hc.C, nm.data());
        CacheResult cr =
            cg.get_or_build(0u, 1u, nm.data(), CancelStage::BeforeCommit);
        bool ok = cr.cancelled;
        bool full = false;
        SchedulePayload* again = hc.call(cg, e, 0u, 0u, mid_base, &e1, oc, &full);
        ok &= full && again == oldp && payload_hash(*oldp) == old_hash &&
              bit_diffs(oc, canon) == 0u;
        check(ok, "cache_cancel_key_miss_preserves_old_bucket");
    }
    check(cache.stats.full_hits > 0u && cache.stats.partial_hits > 0u &&
              cache.stats.misses > 0u,
          "cache_stats_exercised");
}

void test_signed_zero_and_mutations() {
    Expert e = make_signed_zero_witness_expert();
    const u32 G = e.G;
    check(e.safe_min_exp[0] == 155u && e.force_mask[0] == 0u &&
              e.force_mask[1] == 0u,
          "witness_metadata_safe_155");
    CacheHarness h;
    std::vector<float> mid_safe(size_t(e.K), 0.0f), mid_tiny(size_t(e.K), 0.0f);
    for (u32 j = 0u; j < 32u; ++j) {
        mid_safe[j] = bitsf(u32(155u) << 23u);  // 2^28
        mid_tiny[j] = bitsf(u32(97u) << 23u);   // 2^-30
    }
    u32 err = 0u;
    std::vector<float> canon_safe = h.canonical(e, mid_safe, err);
    std::vector<float> canon_tiny = h.canonical(e, mid_tiny, err);
    UserCache cache(G, 4u);
    std::vector<float> out;
    (void)h.call(cache, e, 0u, 0u, mid_safe, &err, out);
    check(bit_diffs(out, canon_safe) == 0u, "signed_zero_safe_call_exact");
    bool full = false;
    SchedulePayload* p =
        h.call(cache, e, 0u, 0u, mid_tiny, &err, out, &full);
    const bool expected_tiny = (fbits(canon_tiny[0]) == 0x00000000u);
    check(!full && p && bit_diffs(out, canon_tiny) == 0u && expected_tiny,
          "signed_zero_changed_magnitude_cache_exact",
          "canon=" + hexbits(canon_tiny[0]) + " out=" + hexbits(out[0]));

    // Naive zero-mask-keyed cache is falsified on the same constant pattern.
    NaiveZeroMaskCache naive(e);
    std::vector<float> nout(size_t(e.N), 0.0f);
    (void)naive.get(mid_safe.data(), h.rows, h.C);
    SchedulePayload* np = naive.get(mid_tiny.data(), h.rows, h.C);
    (void)consume_entry<kModeGlist, 0u>(
        e, mid_tiny.data(), h.rows, h.C, np, nullptr, nullptr, nout.data());
    check(bit_diffs(nout, canon_tiny) > 0u &&
              fbits(nout[0]) == 0x80000000u &&
              fbits(canon_tiny[0]) == 0x00000000u,
          "negative_naive_zero_mask_cache_fails",
          "naive=" + hexbits(nout[0]) + " canon=" + hexbits(canon_tiny[0]));

    // One-neuron unsafe escalation: partial reuse must change only bit 0.
    std::vector<float> mid_safe_mix(size_t(e.K), 0.0f);
    std::vector<float> mid_tiny_mix(size_t(e.K), 0.0f);
    for (u32 j = 0u; j < 32u; ++j) {
        mid_safe_mix[j] = (j == 0u) ? bitsf(u32(155u) << 23u) : 1.0f;
        mid_tiny_mix[j] = (j == 0u) ? bitsf(u32(97u) << 23u) : 1.0f;
    }
    UserCache cm(G, 4u);
    (void)h.call(cm, e, 0u, 0u, mid_safe_mix, &err, out);
    const u64 ch_before = cm.stats.changed_neurons;
    bool mix_full = false;
    (void)h.call(cm, e, 0u, 0u, mid_tiny_mix, &err, out, &mix_full);
    check(!mix_full && cm.stats.changed_neurons == ch_before + 1ull,
          "one_neuron_unsafe_partial_reuse");
}

void test_privacy_and_negative_controls() {
    Expert e = make_random_expert(128u, 256u, 0xD11B0001ull, false);
    const u32 G = e.G;
    CacheHarness h;
    std::vector<u32> masks(G, 0u);
    Rng rng(0xD11B0002ull);
    for (u32 g = 0u; g < G; ++g) masks[g] = u32(rng.next() & 0xFFFFFFFFu);
    std::vector<float> mid(size_t(e.K), 0.0f);
    fill_mid_pattern(e, mid, 0u, masks, 0xD11B0003ull);
    u32 err = 0u;
    std::vector<float> canon = h.canonical(e, mid, err);
    std::vector<float> oa, ob;
    bool full = false;

    UserCache ca(G, 8u), cb(G, 8u);
    SchedulePayload* pa = h.call(ca, e, 0u, 0u, mid, &err, oa);
    check(pa && ca.stats.misses == 1u && bit_diffs(oa, canon) == 0u,
          "privacy_user_a_cold");
    (void)h.call(ca, e, 0u, 0u, mid, &err, oa, &full);
    check(full, "privacy_user_a_hit");
    SchedulePayload* pb = h.call(cb, e, 0u, 0u, mid, &err, ob);
    check(pb && cb.stats.full_hits == 0u && cb.stats.misses == 1u &&
              pb != pa && pb->masks.data() != pa->masks.data() &&
              bit_diffs(ob, canon) == 0u,
          "privacy_user_b_does_not_hit_a");
    (void)h.call(cb, e, 0u, 0u, mid, &err, ob, &full);
    check(full, "privacy_user_b_own_hit");
    ca.invalidate_all();
    (void)h.call(ca, e, 0u, 0u, mid, &err, oa, &full);
    check(!full, "privacy_invalidate_a_forces_a_miss");
    (void)h.call(cb, e, 0u, 0u, mid, &err, ob, &full);
    check(full && bit_diffs(ob, canon) == 0u,
          "privacy_invalidate_a_leaves_b_intact");

    // Negative control: a shared cache would have handed A's schedule to B.
    UserCache shared(G, 8u);
    (void)h.call(shared, e, 0u, 0u, mid, &err, oa);
    (void)h.call(shared, e, 0u, 0u, mid, &err, ob, &full);
    check(full && shared.stats.full_hits == 1u,
          "negative_shared_cache_cross_user_hit",
          "hits=" + std::to_string(shared.stats.full_hits));

    // Scrub leaves no schedule bytes in buffers.
    ca.scrub_all();
    bool zeroed = true;
    for (const auto& b : ca.table) {
        if (b.active != -1) zeroed = false;
        for (int k = 0; k < 2; ++k) {
            for (u32 x : b.buf[k].masks) zeroed &= (x == 0u);
            for (u16 x : b.buf[k].counts) zeroed &= (x == 0u);
            for (u8 x : b.buf[k].glists) zeroed &= (x == 0u);
            for (u8 x : b.buf[k].order) zeroed &= (x == 0u);
        }
    }
    check(zeroed, "privacy_scrub_zeroes_payload_buffers");

    // Cancellation on a cold miss must leave no valid entry.
    {
        UserCache cold(G, 4u);
        std::vector<u32> nm(G, 0u);
        compute_masks(e, mid.data(), h.rows, h.C, nm.data());
        CacheResult cr =
            cold.get_or_build(5u, 5u, nm.data(), CancelStage::MidRebuild);
        bool ok = cr.cancelled && cold.stats.cancelled == 1u;
        for (const auto& b : cold.table)
            if (b.active != -1) ok = false;
        (void)h.call(cold, e, 5u, 5u, mid, &err, oa, &full);
        ok &= !full && bit_diffs(oa, canon) == 0u;
        check(ok, "cache_cancel_cold_leaves_no_valid_entry");
    }
}

void test_order_and_inplace_negatives() {
    // Reversed active-group order changes FP32 FMA result on at least one case.
    bool found_order_diff = false;
    u32 found_diffs = 0u;
    for (u32 seed = 0u; seed < 12u && !found_order_diff; ++seed) {
        Expert e = make_random_expert(128u, 128u, 0xD11D0000ull + seed, false);
        std::vector<float> mid(size_t(e.K), 0.0f);
        Rng rng(0xD11E0000ull + seed);
        for (u32 k = 0u; k < e.K; ++k) {
            const u32 ef = 105u + rng.below(35u);
            const u32 mant = u32(rng.next() & 0x7FFFFFull);
            const u32 sign = (rng.next() & 1ull) ? 0x80000000u : 0u;
            mid[k] = bitsf(sign | (ef << 23u) | mant);
        }
        const u32 rows[1] = {0u};
        std::vector<u32> masks(e.G, 0u);
        compute_masks(e, mid.data(), rows, 1u, masks.data());
        SchedulePayload ws, rev;
        ws.resize(e.G);
        std::memcpy(ws.masks.data(), masks.data(), size_t(e.G) * 4u);
        materialize_lists(ws.masks.data(), e.G, ws.counts.data(),
                          ws.glists.data(), ws.order.data());
        rev = ws;
        for (u32 j = 0u; j < 32u; ++j) {
            u8* rowp = rev.glists.data() + size_t(j) * e.G;
            std::reverse(rowp, rowp + rev.counts[j]);
        }
        std::vector<float> canon(size_t(e.N), 0.0f), mutated(size_t(e.N), 0.0f);
        (void)consume_entry<kModeDense, 0u>(e, mid.data(), rows, 1u, nullptr,
                                            nullptr, nullptr, canon.data());
        (void)consume_entry<kModeGlist, 0u>(e, mid.data(), rows, 1u, &rev,
                                            nullptr, nullptr, mutated.data());
        const u32 d = bit_diffs(canon, mutated);
        if (d != 0u) {
            found_order_diff = true;
            found_diffs = d;
        }
    }
    check(found_order_diff, "negative_reversed_glist_order_fails",
          "diffs=" + std::to_string(found_diffs));

    // Negative control: in-place partial update destroyed by cancellation
    // corrupts the previous schedule; staged cache tests above do not.
    Expert e = make_random_expert(128u, 256u, 0xD11F1001ull, false);
    const u32 G = e.G;
    CacheHarness h;
    std::vector<u32> old_masks(G, 0u), new_masks(G, 0u);
    for (u32 g = 0u; g < G; ++g) {
        old_masks[g] = (g & 1u) ? 0x55555555u : 0xAAAAAAAAu;
        new_masks[g] = ~old_masks[g];
    }
    std::vector<float> mid_old(size_t(e.K), 0.0f);
    fill_mid_pattern(e, mid_old, 0u, old_masks, 0xD11F1002ull);
    SchedulePayload old_s, new_s;
    old_s.resize(G);
    new_s.resize(G);
    compute_masks(e, mid_old.data(), h.rows, h.C, old_masks.data());
    materialize_lists(old_masks.data(), G, old_s.counts.data(),
                      old_s.glists.data(), old_s.order.data());
    materialize_lists(new_masks.data(), G, new_s.counts.data(),
                      new_s.glists.data(), new_s.order.data());
    SchedulePayload corrupted = old_s;
    for (u32 j = 0u; j < 16u; ++j) {
        corrupted.counts[j] = new_s.counts[j];
        std::memcpy(corrupted.glists.data() + size_t(j) * G,
                    new_s.glists.data() + size_t(j) * G, G);
    }
    std::vector<float> canon(size_t(e.N), 0.0f), badout(size_t(e.N), 0.0f);
    (void)consume_entry<kModeDense, 0u>(e, mid_old.data(), h.rows, h.C,
                                        nullptr, nullptr, nullptr, canon.data());
    (void)consume_entry<kModeGlist, 0u>(e, mid_old.data(), h.rows, h.C,
                                        &corrupted, nullptr, nullptr,
                                        badout.data());
    check(bit_diffs(canon, badout) > 0u,
          "negative_inplace_cancel_corrupts_old",
          "diffs=" + std::to_string(bit_diffs(canon, badout)));
}

int run_tests() {
    fill_weight_table();
    test_weight_table_and_metadata();
    test_builder_fixture();
    test_parity_fuzz();
    test_cache_lifecycle();
    test_signed_zero_and_mutations();
    test_privacy_and_negative_controls();
    test_order_and_inplace_negatives();
    std::printf("TESTS total=%d failures=%d\n", g_tests, g_fail);
    return g_fail;
}

}  // namespace d11
