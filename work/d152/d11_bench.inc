namespace d11 {

volatile u64 g_sink = 0ull;

struct Timing {
    double median_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    int reps = 0;
};

struct NamedCase {
    std::string name;
    std::function<void()> fn;
    u64 calls = 1u;
};

void warm_cases(const std::vector<NamedCase>& cases, int rounds) {
    for (int r = 0; r < rounds; ++r)
        for (const auto& c : cases) c.fn();
}

std::vector<Timing> measure_interleaved(const std::vector<NamedCase>& cases,
                                        int rounds) {
    std::vector<std::vector<double>> samples(cases.size());
    using clock = std::chrono::steady_clock;
    for (int r = 0; r < rounds; ++r) {
        for (size_t step = 0u; step < cases.size(); ++step) {
            const size_t idx = (r & 1) ? (cases.size() - 1u - step) : step;
            const auto t0 = clock::now();
            cases[idx].fn();
            const auto t1 = clock::now();
            samples[idx].push_back(
                std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    std::vector<Timing> out(cases.size());
    for (size_t i = 0u; i < cases.size(); ++i) {
        auto v = samples[i];
        std::sort(v.begin(), v.end());
        out[i].reps = int(v.size());
        out[i].min_us = v.front();
        out[i].max_us = v.back();
        out[i].median_us = v[v.size() / 2u];
    }
    return out;
}

void print_time(const NamedCase& c, const Timing& t) {
    std::printf(
        "TIME %-30s us/rep=%10.2f min=%10.2f max=%10.2f us/call=%8.2f "
        "reps=%d calls/rep=%llu\n",
        c.name.c_str(), t.median_us, t.min_us, t.max_us,
        t.median_us / double(c.calls), t.reps,
        static_cast<unsigned long long>(c.calls));
}

struct BenchData {
    Expert ex;
    CompactRouteTable route;
    u32 U = 10u, N = 1536u;
    std::vector<u32> rows = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u};
    std::vector<std::vector<u32>> pat_base, pat_partial;
    std::vector<std::vector<u32>> pat_all[4];
    std::vector<float> mid_base, mid_diffmag, mid_partial;
    std::vector<float> mid_all[4];
    std::vector<float> canon_base, canon_diffmag, canon_partial;
    std::vector<float> canon_all[4];
};

void build_patterns(const Expert& e, u64 seed, double q,
                    std::vector<std::vector<u32>>& patterns) {
    Rng rng(seed);
    patterns.resize(10u);
    for (u32 z = 0u; z < 10u; ++z) {
        patterns[z].assign(e.G, 0u);
        for (u32 g = 0u; g < e.G; ++g) {
            u32 w = 0u;
            for (u32 j = 0u; j < 32u; ++j) {
                const double u = double(rng.next() >> 11u) / 9007199254740992.0;
                if (u < q) w |= (1u << j);
            }
            patterns[z][g] = w;
        }
        if (patterns[z][0] == 0u) patterns[z][0] = 0x0000000Fu;
    }
}

void fill_mid_matrix(const Expert& e,
                     const std::vector<std::vector<u32>>& pats, u64 seed,
                     std::vector<float>& mid, bool diffmag) {
    mid.assign(size_t(10u) * e.K, 0.0f);
    for (u32 z = 0u; z < 10u; ++z) {
        if (diffmag)
            fill_mid_diffmag(e, mid, z, pats[z], seed + z * 173u);
        else
            fill_mid_pattern(e, mid, z, pats[z], seed + z * 131u);
    }
}

std::vector<float> canonical_matrix(const Expert& e,
                                    const std::vector<float>& mid) {
    std::vector<float> out(size_t(10u) * e.N, 0.0f);
    for (u32 z = 0u; z < 10u; ++z) {
        const u32 rs[1] = {z};
        (void)consume_entry<kModeDense, 0u>(e, mid.data(), rs, 1u, nullptr,
                                            nullptr, nullptr, out.data());
    }
    return out;
}

bool equal_rows(const std::vector<float>& a, const std::vector<float>& b,
                const std::vector<u32>& rows, u32 N, u32& diffs) {
    diffs = 0u;
    for (u32 row : rows)
        for (u32 n = 0u; n < N; ++n)
            if (fbits(a[size_t(row) * N + n]) != fbits(b[size_t(row) * N + n]))
                ++diffs;
    return diffs == 0u;
}

BenchData make_bench_data(double q) {
    BenchData b;
    b.ex = make_random_expert(1536u, 2400u, 0xD11B0001ull, false);
    const int32_t ids[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    u32 U = 0u;
    const u32 rerr = compact_route(ids, 1u, 10u, 512u, b.route, U);
    if (rerr != kErrNone || U != 10u)
        std::printf("FAIL bench_route err=%u U=%u\n", rerr, U);
    b.N = b.ex.N;

    build_patterns(b.ex, 0xD11B1001ull, q, b.pat_base);
    b.pat_partial = b.pat_base;
    for (u32 z = 0u; z < 10u; ++z)
        if (b.ex.G > 1u) b.pat_partial[z][1] ^= 0x000000FFu;
    for (u32 c = 0u; c < 4u; ++c)
        build_patterns(b.ex, 0xD11B2000ull + c, q, b.pat_all[c]);
    // Make every cyclic ring step change all 32 neuron masks.
    for (u32 c = 0u; c < 4u; ++c) {
        const u32 prev = (c + 3u) & 3u;
        for (u32 z = 0u; z < 10u; ++z) {
            for (u32 j = 0u; j < 32u; ++j) {
                const u32 g = (j + 11u * c) % b.ex.G;
                const u32 pbit = (b.pat_all[prev][z][g] >> j) & 1u;
                b.pat_all[c][z][g] =
                    (b.pat_all[c][z][g] & ~(1u << j)) | ((pbit ^ 1u) << j);
            }
        }
    }

    fill_mid_matrix(b.ex, b.pat_base, 0xD11B3001ull, b.mid_base, false);
    fill_mid_matrix(b.ex, b.pat_base, 0xD11B3002ull, b.mid_diffmag, true);
    fill_mid_matrix(b.ex, b.pat_partial, 0xD11B3003ull, b.mid_partial, false);
    for (u32 c = 0u; c < 4u; ++c)
        fill_mid_matrix(b.ex, b.pat_all[c], 0xD11B4000ull + c, b.mid_all[c],
                        false);

    u32 unsafe_total = 0u;
    bool inv = true;
    u64 active_pairs = 0u, active_groups = 0u;
    u64 bgm_block_checks[3] = {0u, 0u, 0u};
    u64 bgm_bit_tests[3] = {0u, 0u, 0u};
    u64 wb_block_checks[3] = {0u, 0u, 0u};
    u64 wb_terms[3] = {0u, 0u, 0u};
    std::vector<std::vector<u32>> masks_base(10u);
    for (u32 z = 0u; z < 10u; ++z) {
        const u32 rs[1] = {z};
        masks_base[z].assign(b.ex.G, 0u);
        unsafe_total |= compute_masks(b.ex, b.mid_base.data(), rs, 1u,
                                      masks_base[z].data());
        std::vector<u32> pm(b.ex.G, 0u), dm(b.ex.G, 0u);
        compute_masks(b.ex, b.mid_partial.data(), rs, 1u, pm.data());
        compute_masks(b.ex, b.mid_diffmag.data(), rs, 1u, dm.data());
        u32 changed = 0u, magdiff = 0u;
        for (u32 g = 0u; g < b.ex.G; ++g) {
            changed |= masks_base[z][g] ^ pm[g];
            magdiff |= masks_base[z][g] ^ dm[g];
            active_pairs += u64(__builtin_popcount(masks_base[z][g]));
            if (masks_base[z][g] != 0u) active_groups++;
        }
        inv &= (__builtin_popcount(changed) == 8) && (magdiff == 0u);
        for (u32 c = 0u; c < 4u; ++c) {
            std::vector<u32> mc(b.ex.G, 0u), mp(b.ex.G, 0u);
            compute_masks(b.ex, b.mid_all[c].data(), rs, 1u, mc.data());
            compute_masks(b.ex, b.mid_all[(c + 3u) & 3u].data(), rs, 1u,
                          mp.data());
            u32 ch = 0u;
            for (u32 g = 0u; g < b.ex.G; ++g) ch |= mc[g] ^ mp[g];
            inv &= (ch == 0xFFFFFFFFu);
        }
        for (u32 bi = 0u; bi < 3u; ++bi) {
            const u32 bg = (bi == 0u) ? 1u : (bi == 1u) ? 2u : 4u;
            for (u32 g0 = 0u; g0 < b.ex.G; g0 += bg) {
                const u32 qmax = std::min(bg, b.ex.G - g0);
                u32 any = 0u;
                for (u32 qq = 0u; qq < qmax; ++qq)
                    any |= masks_base[z][g0 + qq];
                bgm_block_checks[bi] += 32u;  // per neuron block check
                wb_block_checks[bi] += 1u;
                if (any != 0u) {
                    bgm_bit_tests[bi] += u64(qmax) * 32u;
                    wb_terms[bi] += u64(qmax) * 32u;
                }
            }
        }
    }
    const u64 tiles = b.N / kTileRows;
    const u64 nib_bytes = active_pairs * tiles * 64ull;
    const u64 scale_bytes = active_groups * tiles * 128ull;
    std::printf("BENCH_INVARIANTS ok=%d unsafe=%u q=%.3f G=%u N=%u K=%u\n",
                int(inv), unsafe_total, q, b.ex.G, b.ex.N, b.ex.K);
    std::printf("WORK active_pairs=%llu active_groups=%llu tiles=%llu "
                "weight_nibble_B=%llu weight_scale_B=%llu\n",
                (unsigned long long)active_pairs,
                (unsigned long long)active_groups, (unsigned long long)tiles,
                (unsigned long long)nib_bytes,
                (unsigned long long)scale_bytes);
    std::printf(
        "WORK bgm_block_checks_32_64_128=%llu,%llu,%llu "
        "bgm_bit_tests_32_64_128=%llu,%llu,%llu "
        "wb_block_checks_32_64_128=%llu,%llu,%llu "
        "wb_terms_32_64_128=%llu,%llu,%llu\n",
        (unsigned long long)(bgm_block_checks[0] * tiles),
        (unsigned long long)(bgm_block_checks[1] * tiles),
        (unsigned long long)(bgm_block_checks[2] * tiles),
        (unsigned long long)(bgm_bit_tests[0] * tiles),
        (unsigned long long)(bgm_bit_tests[1] * tiles),
        (unsigned long long)(bgm_bit_tests[2] * tiles),
        (unsigned long long)(wb_block_checks[0] * tiles),
        (unsigned long long)(wb_block_checks[1] * tiles),
        (unsigned long long)(wb_block_checks[2] * tiles),
        (unsigned long long)(wb_terms[0] * tiles),
        (unsigned long long)(wb_terms[1] * tiles),
        (unsigned long long)(wb_terms[2] * tiles));
    std::printf("WORK masks_B=%llu glist_full_B=%llu "
                "cache_payload_per_buffer_B=%llu cache_64x2_B=%llu "
                "cache_16x2_B=%llu\n",
                10ull * b.ex.G * 4ull, 10ull * 32ull * b.ex.G,
                64ull + u64(b.ex.G) * 4ull + 32ull * u64(b.ex.G) + 16ull,
                64ull * 2ull *
                    (64ull + u64(b.ex.G) * 4ull + 32ull * u64(b.ex.G) + 16ull),
                16ull * 2ull *
                    (64ull + u64(b.ex.G) * 4ull + 32ull * u64(b.ex.G) + 16ull));
    std::printf(
        "WORK producer_saved_mid_read_B=%llu producer_meta_read_B=%llu "
        "producer_active_unsafe_write_B=%llu producer_ballots=%llu "
        "producer_classify_ops=%llu producer_unsafe_agg_or_ops=%llu "
        "removed_separate_launch=1 glist_materialization_still_needed_B=%llu\n",
        10ull * b.ex.K * 4ull,
        10ull * (u64(b.ex.G) * 32ull + u64(b.ex.G) * 4ull),
        10ull * 2ull * u64(b.ex.G) * 4ull,
        10ull * 2ull * u64(b.ex.G),
        10ull * u64(b.ex.K),
        10ull * 2ull * u64(b.ex.G),
        10ull * 32ull * u64(b.ex.G));

    b.canon_base = canonical_matrix(b.ex, b.mid_base);
    b.canon_diffmag = canonical_matrix(b.ex, b.mid_diffmag);
    b.canon_partial = canonical_matrix(b.ex, b.mid_partial);
    for (u32 c = 0u; c < 4u; ++c)
        b.canon_all[c] = canonical_matrix(b.ex, b.mid_all[c]);
    return b;
}

void run_benchmarks() {
    std::printf(
        "\n=== D11 host CPU prototype (L3, synthetic; no hardware claim) ===\n");
    const double q = 0.5;
    BenchData b = make_bench_data(q);
    const u32 G = b.ex.G, N = b.ex.N;

    std::vector<u32> temp_masks(G, 0u);
    SchedulePayload ws;
    ws.resize(G);
    BlockedNM nm;

    UserCache cache_full(G, 64u), cache_mag(G, 64u), cache_part(G, 64u);
    UserCache cache_allc(G, 64u), cache_cold(G, 64u), cache_cancel(G, 64u);
    UserCache cache_scrub(G, 64u), cache_inval(G, 64u);
    auto warm_base = [&](UserCache& c, const std::vector<float>& mid) {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, mid.data(), rs, 1u, temp_masks.data());
            (void)c.get_or_build(0u, z, temp_masks.data());
        }
    };
    warm_base(cache_full, b.mid_base);
    warm_base(cache_mag, b.mid_base);
    warm_base(cache_part, b.mid_base);
    for (u32 z = 0u; z < 10u; ++z) {
        const u32 rs[1] = {z};
        compute_masks(b.ex, b.mid_all[0].data(), rs, 1u, temp_masks.data());
        (void)cache_allc.get_or_build(0u, z, temp_masks.data());
    }
    warm_base(cache_cancel, b.mid_base);
    warm_base(cache_scrub, b.mid_base);
    warm_base(cache_inval, b.mid_base);

    // --- Schedule-only stage (interleaved rounds) ---
    u32 s_phase = 0u;
    u32 s_ring = 1u;
    u32 s_cold_seq = 0u;
    std::vector<NamedCase> sched_cases;
    sched_cases.push_back({"schedule_baseline_list", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, ws.masks.data());
            materialize_lists(ws.masks.data(), G, ws.counts.data(),
                              ws.glists.data(), ws.order.data());
            g_sink ^= ws.masks[0] ^ ws.order[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_masks_only", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, temp_masks.data());
            g_sink ^= temp_masks[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_blocked_nm_build", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, temp_masks.data());
            nm.build(temp_masks.data(), G);
            g_sink ^= nm.bits[0][0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_full_hit", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, temp_masks.data());
            CacheResult r = cache_full.get_or_build(0u, z, temp_masks.data());
            g_sink ^= r.payload->masks[0] ^ r.payload->order[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_diffmag_hit", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_diffmag.data(), rs, 1u,
                          temp_masks.data());
            CacheResult r = cache_mag.get_or_build(0u, z, temp_masks.data());
            g_sink ^= r.payload->masks[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_partial_8n", [&]() {
        const auto& mid = (s_phase == 0u) ? b.mid_partial : b.mid_base;
        s_phase ^= 1u;
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, mid.data(), rs, 1u, temp_masks.data());
            CacheResult r = cache_part.get_or_build(0u, z, temp_masks.data());
            g_sink ^= r.payload->counts[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_allchange", [&]() {
        const u32 c = s_ring;
        s_ring = (s_ring + 1u) & 3u;
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_all[c].data(), rs, 1u, temp_masks.data());
            CacheResult r = cache_allc.get_or_build(0u, z, temp_masks.data());
            g_sink ^= r.payload->counts[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_cold_keys", [&]() {
        const u32 layer = 100u + s_cold_seq++;
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, temp_masks.data());
            CacheResult r = cache_cold.get_or_build(layer, z, temp_masks.data());
            g_sink ^= r.payload->masks[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_cancel_stage", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_partial.data(), rs, 1u,
                          temp_masks.data());
            CacheResult r = cache_cancel.get_or_build(
                0u, z, temp_masks.data(), CancelStage::BeforeCommit);
            g_sink ^= u64(r.cancelled);
        }
    }, 10u});
    sched_cases.push_back({"schedule_producer_emit_masks", [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            producer_emit_masks(b.ex, b.mid_base.data(), rs, 1u,
                                temp_masks.data());
            g_sink ^= temp_masks[0];
        }
    }, 10u});
    sched_cases.push_back({"schedule_cache_invalidate", [&]() {
        cache_inval.invalidate_all();
        g_sink ^= cache_inval.epoch;
    }, 1u});
    sched_cases.push_back({"schedule_cache_scrub64", [&]() {
        cache_scrub.scrub_all();
        g_sink ^= cache_scrub.table[0].buf[0].masks[0];
    }, 1u});

    warm_cases(sched_cases, 8);
    const CacheStats st_hit_before = cache_full.stats;
    const CacheStats st_mag_before = cache_mag.stats;
    const CacheStats st_part_before = cache_part.stats;
    const CacheStats st_allc_before = cache_allc.stats;
    const CacheStats st_cold_before = cache_cold.stats;
    const CacheStats st_cancel_before = cache_cancel.stats;
    const int sched_rounds = 15;
    std::vector<Timing> sched_times =
        measure_interleaved(sched_cases, sched_rounds);
    const CacheStats st_hit = cache_full.stats;
    const CacheStats st_mag = cache_mag.stats;
    const CacheStats st_part = cache_part.stats;
    const CacheStats st_allc = cache_allc.stats;
    const CacheStats st_cold = cache_cold.stats;
    const CacheStats st_cancel = cache_cancel.stats;
    std::printf("\n--- Schedule-only stage (10 entries/call, interleaved) ---\n");
    for (size_t i = 0u; i < sched_cases.size(); ++i)
        print_time(sched_cases[i], sched_times[i]);
    std::printf(
        "STATS cache_hit full=%llu partial=%llu miss=%llu commit=%llu changed=%llu\n",
        (unsigned long long)(st_hit.full_hits - st_hit_before.full_hits),
        (unsigned long long)(st_hit.partial_hits - st_hit_before.partial_hits),
        (unsigned long long)(st_hit.misses - st_hit_before.misses),
        (unsigned long long)(st_hit.commits - st_hit_before.commits),
        (unsigned long long)(st_hit.changed_neurons - st_hit_before.changed_neurons));
    std::printf("STATS cache_mag full=%llu miss=%llu\n",
                (unsigned long long)(st_mag.full_hits - st_mag_before.full_hits),
                (unsigned long long)(st_mag.misses - st_mag_before.misses));
    std::printf("STATS cache_partial partial=%llu changed=%llu commit=%llu\n",
                (unsigned long long)(st_part.partial_hits - st_part_before.partial_hits),
                (unsigned long long)(st_part.changed_neurons - st_part_before.changed_neurons),
                (unsigned long long)(st_part.commits - st_part_before.commits));
    std::printf("STATS cache_allchange partial=%llu changed=%llu commit=%llu\n",
                (unsigned long long)(st_allc.partial_hits - st_allc_before.partial_hits),
                (unsigned long long)(st_allc.changed_neurons - st_allc_before.changed_neurons),
                (unsigned long long)(st_allc.commits - st_allc_before.commits));
    std::printf("STATS cache_cold miss=%llu evict=%llu commit=%llu\n",
                (unsigned long long)(st_cold.misses - st_cold_before.misses),
                (unsigned long long)(st_cold.evictions - st_cold_before.evictions),
                (unsigned long long)(st_cold.commits - st_cold_before.commits));
    std::printf("STATS cache_cancel cancelled=%llu commit=%llu\n",
                (unsigned long long)(st_cancel.cancelled - st_cancel_before.cancelled),
                (unsigned long long)(st_cancel.commits - st_cancel_before.commits));

    // --- Complete matched work ---
    std::printf(
        "\n--- Complete matched work (schedule + exact W2 consumer) ---\n");
    std::vector<float> out(size_t(10u) * N, 0.0f);
    bool verify_ok = true;
    auto verify_case = [&](const char* name, const std::vector<float>& ref) {
        u32 d = 0u;
        const bool eq = equal_rows(out, ref, b.rows, N, d);
        if (!eq) std::printf("FAIL complete %s diff=%u\n", name, d);
        return eq;
    };
    auto consume_blocked_entry = [&](int mode, u32 B, u32 z) {
        const u32 rs[1] = {z};
        compute_masks(b.ex, b.mid_base.data(), rs, 1u, temp_masks.data());
        u32 err = 0u;
        if (mode == kModeBlockNM) {
            nm.build(temp_masks.data(), G);
            if (B == 32u)
                err = consume_entry<kModeBlockNM, 32u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, nullptr, &nm,
                    out.data());
            else if (B == 64u)
                err = consume_entry<kModeBlockNM, 64u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, nullptr, &nm,
                    out.data());
            else
                err = consume_entry<kModeBlockNM, 128u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, nullptr, &nm,
                    out.data());
        } else if (mode == kModeBlockGM) {
            if (B == 32u)
                err = consume_entry<kModeBlockGM, 32u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                    nullptr, out.data());
            else if (B == 64u)
                err = consume_entry<kModeBlockGM, 64u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                    nullptr, out.data());
            else
                err = consume_entry<kModeBlockGM, 128u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                    nullptr, out.data());
        } else {
            if (B == 32u)
                err = consume_entry<kModeWeightBlock, 32u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                    nullptr, out.data());
            else if (B == 64u)
                err = consume_entry<kModeWeightBlock, 64u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                    nullptr, out.data());
            else
                err = consume_entry<kModeWeightBlock, 128u>(
                    b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                    nullptr, out.data());
        }
        g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
    };

    const auto complete_baseline = [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, ws.masks.data());
            materialize_lists(ws.masks.data(), G, ws.counts.data(),
                              ws.glists.data(), ws.order.data());
            const u32 err = consume_entry<kModeGlist, 0u>(
                b.ex, b.mid_base.data(), rs, 1u, &ws, nullptr, nullptr,
                out.data());
            g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
        }
    };
    complete_baseline();
    verify_ok &= verify_case("baseline", b.canon_base);

    UserCache cfull(G, 64u);
    warm_base(cfull, b.mid_base);
    const auto complete_cache_hit = [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_base.data(), rs, 1u, temp_masks.data());
            CacheResult r = cfull.get_or_build(0u, z, temp_masks.data());
            const u32 err = consume_entry<kModeGlist, 0u>(
                b.ex, b.mid_base.data(), rs, 1u, r.payload, nullptr, nullptr,
                out.data());
            g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
        }
    };
    complete_cache_hit();
    verify_ok &= verify_case("cache_hit", b.canon_base);

    UserCache cmag(G, 64u);
    warm_base(cmag, b.mid_base);
    const auto complete_cache_mag = [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_diffmag.data(), rs, 1u,
                          temp_masks.data());
            CacheResult r = cmag.get_or_build(0u, z, temp_masks.data());
            const u32 err = consume_entry<kModeGlist, 0u>(
                b.ex, b.mid_diffmag.data(), rs, 1u, r.payload, nullptr, nullptr,
                out.data());
            g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
        }
    };
    complete_cache_mag();
    verify_ok &= verify_case("cache_diffmag", b.canon_diffmag);

    UserCache cpart(G, 64u);
    warm_base(cpart, b.mid_base);
    u32 cphase = 0u;
    const auto complete_cache_part = [&]() {
        const auto& mid = (cphase == 0u) ? b.mid_partial : b.mid_base;
        cphase ^= 1u;
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, mid.data(), rs, 1u, temp_masks.data());
            CacheResult r = cpart.get_or_build(0u, z, temp_masks.data());
            const u32 err = consume_entry<kModeGlist, 0u>(
                b.ex, mid.data(), rs, 1u, r.payload, nullptr, nullptr,
                out.data());
            g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
        }
    };
    complete_cache_part();
    verify_ok &= verify_case("cache_partial", b.canon_partial);
    complete_cache_part();
    verify_ok &= verify_case("cache_partial_base", b.canon_base);
    cphase = 0u;  // state is back to base after two calls

    UserCache callc(G, 64u);
    {
        std::vector<u32> m(G, 0u);
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_all[0].data(), rs, 1u, m.data());
            (void)callc.get_or_build(0u, z, m.data());
        }
    }
    u32 cring = 1u;
    const auto complete_cache_allc = [&]() {
        const u32 c = cring;
        cring = (cring + 1u) & 3u;
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            compute_masks(b.ex, b.mid_all[c].data(), rs, 1u, temp_masks.data());
            CacheResult r = callc.get_or_build(0u, z, temp_masks.data());
            const u32 err = consume_entry<kModeGlist, 0u>(
                b.ex, b.mid_all[c].data(), rs, 1u, r.payload, nullptr, nullptr,
                out.data());
            g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
        }
    };
    cring = 1u;
    for (u32 step = 0u; step < 4u; ++step) {
        const u32 c = cring;
        complete_cache_allc();
        verify_ok &= verify_case("cache_allchange", b.canon_all[c]);
    }
    cring = 1u;

    auto make_blocked_lambda = [&](int mode, u32 B) {
        return [&, mode, B]() {
            for (u32 z = 0u; z < 10u; ++z) consume_blocked_entry(mode, B, z);
        };
    };
    auto verify_blocked_once = [&](int mode, u32 B, const char* name) {
        for (u32 z = 0u; z < 10u; ++z) consume_blocked_entry(mode, B, z);
        const bool ok = verify_case(name, b.canon_base);
        return ok;
    };
    const std::function<void()> complete_bnm32 = make_blocked_lambda(kModeBlockNM, 32u);
    const std::function<void()> complete_bnm64 = make_blocked_lambda(kModeBlockNM, 64u);
    const std::function<void()> complete_bnm128 = make_blocked_lambda(kModeBlockNM, 128u);
    const std::function<void()> complete_bgm32 = make_blocked_lambda(kModeBlockGM, 32u);
    const std::function<void()> complete_bgm64 = make_blocked_lambda(kModeBlockGM, 64u);
    const std::function<void()> complete_bgm128 = make_blocked_lambda(kModeBlockGM, 128u);
    const std::function<void()> complete_wb32 = make_blocked_lambda(kModeWeightBlock, 32u);
    const std::function<void()> complete_wb64 = make_blocked_lambda(kModeWeightBlock, 64u);
    const std::function<void()> complete_wb128 = make_blocked_lambda(kModeWeightBlock, 128u);
    verify_ok &= verify_blocked_once(kModeBlockNM, 32u, "blocked_nm32");
    verify_ok &= verify_blocked_once(kModeBlockNM, 64u, "blocked_nm64");
    verify_ok &= verify_blocked_once(kModeBlockNM, 128u, "blocked_nm128");
    verify_ok &= verify_blocked_once(kModeBlockGM, 32u, "blocked_gm32");
    verify_ok &= verify_blocked_once(kModeBlockGM, 64u, "blocked_gm64");
    verify_ok &= verify_blocked_once(kModeBlockGM, 128u, "blocked_gm128");
    verify_ok &= verify_blocked_once(kModeWeightBlock, 32u, "weight_block32");
    verify_ok &= verify_blocked_once(kModeWeightBlock, 64u, "weight_block64");
    verify_ok &= verify_blocked_once(kModeWeightBlock, 128u, "weight_block128");

    const auto complete_producer_gm64 = [&]() {
        for (u32 z = 0u; z < 10u; ++z) {
            const u32 rs[1] = {z};
            producer_emit_masks(b.ex, b.mid_base.data(), rs, 1u,
                                temp_masks.data());
            const u32 err = consume_entry<kModeBlockGM, 64u>(
                b.ex, b.mid_base.data(), rs, 1u, nullptr, temp_masks.data(),
                nullptr, out.data());
            g_sink ^= err ^ u64(fbits(out[size_t(z) * N]));
        }
    };
    complete_producer_gm64();
    verify_ok &= verify_case("producer_gm64", b.canon_base);

    std::vector<NamedCase> complete_cases;
    complete_cases.push_back({"complete_baseline_list", complete_baseline, 1u});
    complete_cases.push_back({"complete_cache_full_hit", complete_cache_hit, 1u});
    complete_cases.push_back({"complete_cache_diffmag_hit", complete_cache_mag, 1u});
    complete_cases.push_back({"complete_cache_partial_8n", complete_cache_part, 1u});
    complete_cases.push_back({"complete_cache_allchange", complete_cache_allc, 1u});
    complete_cases.push_back({"complete_blocked_nm32", complete_bnm32, 1u});
    complete_cases.push_back({"complete_blocked_nm64", complete_bnm64, 1u});
    complete_cases.push_back({"complete_blocked_nm128", complete_bnm128, 1u});
    complete_cases.push_back({"complete_blocked_gm32", complete_bgm32, 1u});
    complete_cases.push_back({"complete_blocked_gm64", complete_bgm64, 1u});
    complete_cases.push_back({"complete_blocked_gm128", complete_bgm128, 1u});
    complete_cases.push_back({"complete_weight_block32", complete_wb32, 1u});
    complete_cases.push_back({"complete_weight_block64", complete_wb64, 1u});
    complete_cases.push_back({"complete_weight_block128", complete_wb128, 1u});
    complete_cases.push_back({"complete_producer_gm64", complete_producer_gm64, 1u});
    warm_cases(complete_cases, 1);
    const int complete_rounds = 7;
    std::vector<Timing> complete_times =
        measure_interleaved(complete_cases, complete_rounds);
    for (size_t i = 0u; i < complete_cases.size(); ++i)
        print_time(complete_cases[i], complete_times[i]);
    std::printf("VERIFY complete_all=%d\n", int(verify_ok));
    const double base_complete = complete_times[0].median_us;
    for (size_t i = 1u; i < complete_cases.size(); ++i)
        std::printf("RATIO %-30s vs_baseline=%.4f\n",
                    complete_cases[i].name.c_str(),
                    complete_times[i].median_us / base_complete);

    auto sched_time_by_name = [&](const char* name) {
        for (size_t i = 0u; i < sched_cases.size(); ++i)
            if (sched_cases[i].name == name) return sched_times[i].median_us;
        return 0.0;
    };
    const double t_sched_base =
        sched_time_by_name("schedule_baseline_list");
    const double t_scan = sched_time_by_name("schedule_masks_only");
    const double t_cache_hit = sched_time_by_name("schedule_cache_full_hit");
    const double t_cache_allc = sched_time_by_name("schedule_cache_allchange");
    const double t_cache_cold = sched_time_by_name("schedule_cache_cold_keys");
    const double t_cache_cancel =
        sched_time_by_name("schedule_cache_cancel_stage");
    const double t_scrub = sched_time_by_name("schedule_cache_scrub64");
    const double t_inval = sched_time_by_name("schedule_cache_invalidate");
    const double f_scan = t_scan / base_complete;
    const double f_sched = t_sched_base / base_complete;
    const double upper_speedup = 1.0 / (1.0 - f_sched);
    std::printf(
        "DERIVED host_scan_fraction=%.6f host_sched_fraction=%.6f "
        "upper_speedup_if_sched_zero=%.6f cache_hit_vs_base=%.4f "
        "cache_allchange_vs_base=%.4f cache_cold_vs_base=%.4f "
        "cache_cancel_vs_base=%.4f scrub64_us=%.2f invalidate_us=%.2f\n",
        f_scan, f_sched, upper_speedup, t_cache_hit / t_sched_base,
        t_cache_allc / t_sched_base, t_cache_cold / t_sched_base,
        t_cache_cancel / t_sched_base, t_scrub, t_inval);

    std::printf(
        "MEM cache64_per_user_B=%zu cache64_8users_B=%zu "
        "cache16_per_user_B=%zu baseline_payload_B=%zu weights_B=%zu\n",
        cache_full.persistent_bytes(), cache_full.persistent_bytes() * 8u,
        size_t(16ull * 2ull *
               (64ull + u64(G) * 4ull + 32ull * u64(G) + 16ull)),
        size_t(G) * 4u + 64u + size_t(32u) * G + 16u,
        b.ex.nibbles.size() + b.ex.scales.size());
}

}  // namespace d11
