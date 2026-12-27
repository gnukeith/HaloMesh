// Force all three tile heights, partial K panels and a nonempty final
// scan lane. The small native fixture supplies six routed matrices and
// the shared FP8 matrix. Verify descriptors separately from result bits.
void grouped_tails(Bench &b, hm_moe_grouped p, const vector<hm_expert> &weights, Buffer<float> &out) {
    using enum hm::bench::Panel;
    for (unsigned count : {15, 16, 512}) {
        vector<hm_expert> experts;
        for (unsigned e = 0; e < count; ++e) experts.push_back(weights[e % 6]);
        experts.push_back(weights.back());
        v9::Routes csr(v9::tail_ids(count), count);
        Buffer<hm_expert> de(experts);
        Buffer<unsigned> off(csr.offsets), jobs(csr.jobs);
        Buffer<uint8_t> scratch(hm_moe_grouped_scratch_bytes(p.m, p.k, p.hidden, count));
        p.expert = de.p;
        p.experts = count;
        p.offsets = off.p;
        p.jobs = jobs.p;
        p.scratch = scratch.p;
        p.scratch_bytes = scratch.size;
        vector<float> want;
        for (auto mode : {padded, compact_bk128, compact_bk64}) {
            scratch.poison();
            out.poison();
            check(hm::bench::grouped(b.ctx, p, mode, mode));
            hm::GroupedScratch layout(p);
            unsigned queued;
            vector<hm::ExpertTile> tiles(hm::tile_capacity(p.m, count));
            check(hipMemcpyAsync(&queued, layout.count, sizeof(queued), hipMemcpyDeviceToHost));
            check(hipMemcpyAsync(tiles.data(), layout.tiles, tiles.size() * sizeof(tiles[0]),
                                 hipMemcpyDeviceToHost));
            auto got = out.read(); // Completes both descriptor reads on the same stream.
            if (b.error.read()[0]) fail("mixed grouped tails rejected");
            unsigned tile = 0, height = hm::expert_rows(p.m, count);
            for (unsigned e = 0; e < count; ++e)
                for (unsigned i = csr.offsets[e]; i < csr.offsets[e + 1]; i += height) {
                    auto t = tiles.at(tile++);
                    if (t.id != e || t.begin != i || t.rows != std::min(height, csr.offsets[e + 1] - i))
                        fail("invalid compact descriptor");
                }
            if (queued != tile) fail("mixed tile count");
            if (mode == padded) want = got;
            Errors err;
            err.name = mode == padded ? "padded tails" : mode == compact_bk128 ? "BK128 tails" : "BK64 tails";
            if (got != want)
                std::fprintf(stderr, "grouped tails experts=%u index=%td\n", count,
                             std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin());
            exact_bits(err, got, want);
        }
    }
}

void grouped_variants(Bench &b, hm_moe_grouped p, Buffer<float> &out, size_t bytes,
                      size_t all_bytes, size_t expert_bytes, const v9::RouteTrace *trace) {
    using enum hm::bench::Panel;
    const unsigned m = p.m, count = p.experts;
    auto compare = [&](bool skew, size_t traffic) {
        auto run = [&](auto gate, auto down) { return hm::bench::grouped(b.ctx, p, gate, down); };
        check(run(padded, padded));
        auto want = out.read();
        if (b.error.read()[0]) fail("padded MoE rejected routes");
        struct Case {
            const char *name, *skew, *replay;
            hm::bench::Panel gate, down;
        };
        std::array<Case, 5> cases{{
            {"padded_bk128", "padded_bk128_skew", "padded_bk128_trace", padded, padded},
            {"compact_bk128", "compact_bk128_skew", "compact_bk128_trace", compact_bk128, compact_bk128},
            {"compact_bk64", "compact_bk64_skew", "compact_bk64_trace", compact_bk64, compact_bk64},
            {"compact_bk128_64", "compact_bk128_64_skew", "compact_bk128_64_trace", compact_bk128, compact_bk64},
            {"compact_bk64_128", "compact_bk64_128_skew", "compact_bk64_128_trace", compact_bk64, compact_bk128},
        }};
        if (b.reverse) std::reverse(cases.begin(), cases.end());
        for (auto c : cases) {
            out.poison();
            b.run(!skew ? c.name : trace ? c.replay : c.skew, m, p.hidden, p.k, traffic,
                  42ull * m * p.hidden * p.k,
                  [&] { return run(c.gate, c.down); },
                  [&](Errors &e) { exact_bits(e, out.read(), want); });
        }
    };
    compare(false, bytes);
    vector<unsigned> offsets(count + 1), jobs(6 * m);
    vector<float> routes(6 * m);
    if (trace) {
        offsets = trace->offsets;
        jobs = trace->jobs;
        routes = trace->routes;
    } else {
        // Use real router output with a deterministic hot pair and a
        // long tail, including experts that are never selected.
        auto bias = random_floats(count);
        bias[0] = bias[1] = 4;
        Buffer<float> logits(random_floats(m * count)), db(bias), dr(routes.size());
        Buffer<unsigned> ids(jobs.size()), hist(count), off(count + 1), dj(jobs.size());
        check(hm_moe_route_topk6_fp32(b.ctx, logits.p, db.p, ids.p, dr.p, hist.p, off.p, dj.p,
                                      m, count));
        offsets = off.read();
        jobs = dj.read();
        routes = dr.read();
        if (b.error.read()[0] || offsets[2] != 2 * m) fail("skewed router control");
    }
    for (unsigned e = 0; e < count; ++e)
        if (offsets[e] == offsets[e + 1]) all_bytes -= expert_bytes;
    Buffer<unsigned> off(offsets), dj(jobs);
    Buffer<float> dr(routes);
    p.offsets = off.p;
    p.jobs = dj.p;
    p.routes = dr.p;
    compare(true, all_bytes);
}

__global__ void check_fp4_strips(unsigned *err) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    unsigned word = (i << 16) | (i ^ 65535);
    auto a = hm::fp4_bf16(word), b = hm::fp4_bf16<true>(word);
    auto c = hm::fp4_bf16<false, true>(word), d = hm::fp4_bf16<true, true>(word);
    unsigned pairs[]{a.lo, a.hi, b.lo, b.hi};
    unsigned scaled[]{c.lo, c.hi, d.lo, d.hi};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        float value = hm::fp4(word >> (4 * j));
        unsigned shift = 16 * (j % 2);
        if (uint16_t(pairs[j / 2] >> shift) != hm::bf16(value) ||
            uint16_t(scaled[j / 2] >> shift) != hm::bf16(value * 1024.f))
            atomicOr(err, 1u);
    }
}

__global__ void check_wave32(unsigned *err) {
    unsigned t = threadIdx.x, lane = t % 32;
    float x = float(int(lane % 5) - 2) * (lane % 3 ? 1.f : 0x1p26f);
    switch (t / 32) {
    case 1: x = lane % 2 ? -0.f : 0.f; break;
    case 2: if (lane % 5 == 0) x = hm::real(0x7fc00001u); break;
    case 3: if (lane % 5 == 0) x = hm::real(0x7f800001u); break;
    case 4: x = -0.f; break;
    case 5: x = lane % 2 ? -INFINITY : INFINITY; break;
    case 6: x = hm::real((lane & 1) << 31 | (lane + 1)); break;
    case 7: x = hm::real(0x7fc12345u); break;
    }
    auto compare = [&]<unsigned Width>() {
        float sum = x, high = x;
        for (unsigned d = Width / 2; d; d /= 2) {
            sum += __shfl_xor(sum, d, Width);
            high = fmaxf(high, __shfl_xor(high, d, Width));
        }
        float got = hm::sum_wave<Width>(x);
        if (hm::bits(got) != hm::bits(sum) ||
            hm::bits(hm::maximum<Width>(x)) != hm::bits(high))
            atomicOr(err, 1u);
    };
    compare.template operator()<4>();
    compare.template operator()<8>();
    compare.template operator()<16>();
    compare.template operator()<32>();
    if (hm::exchange<16>(t) != (t ^ 16)) atomicOr(err, 1u);
    unsigned prefix = hm::scan_wave<false>(lane + 1, lane);
    unsigned suffix = hm::scan_wave<true>(lane + 1, lane);
    if (prefix != (lane + 1) * (lane + 2) / 2 || suffix != 528 - lane * (lane + 1) / 2)
        atomicOr(err, 1u);
    float scale = hm::real(0x3f000000u + lane % 16);
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
        if (hm::bits(hm::wmma_scale(scale, lane / 16, j)) != 0x3f000000u + 2 * j + lane / 16)
            atomicOr(err, 1u);
}

template <size_t Count = 4, class T, class Run>
void compare_loads(Bench &b, std::array<const char *, Count> names, unsigned m, unsigned n, unsigned k,
                   size_t bytes, size_t work, Buffer<T> &out, const vector<T> &want, Run launch) {
    using enum hm::bench::Load;
    constexpr std::array modes{normal, slc, slc_dlc, nt, sm_nt, meta_nt};
    static_assert(Count == 4 || Count == modes.size());
    for (unsigned i = 0; i < Count; ++i) {
        unsigned j = b.reverse ? Count - i - 1 : i;
        out.poison();
        b.run(names[j], m, n, k, bytes, work, [&] { return launch(modes[j]); },
              [&](Errors &e) { exact_bits(e, out.read(), want); });
    }
}

void fp8_variants(Bench &b, const hm_bf16 *x, hm_weights w, Buffer<hm_bf16> &y,
                  const vector<hm_bf16> &want, unsigned m, unsigned g, unsigned n, unsigned k,
                  size_t bytes) {
    auto layout = [&](bool two) {
        using Names = std::array<const char *, 4>;
        Names names = two ? Names{"fp8_256x2_normal", "fp8_256x2_slc", "fp8_256x2_slc_dlc", "fp8_256x2_nt"}
                          : Names{"fp8_512x1_normal", "fp8_512x1_slc", "fp8_512x1_slc_dlc", "fp8_512x1_nt"};
        if (m == 1) names = {"fp8_gemv_normal", "fp8_gemv_slc", "fp8_gemv_slc_dlc", "fp8_gemv_nt"};
        compare_loads(b, names, m, n * g, k, bytes, 2ull * m * n * k * g, y, want, [&](auto mode) {
            return hm::bench::fp8(b.ctx, x, w, y.p, m, g, n, k, mode, two);
        });
    };
    if ((m == 6 || m == 8) && b.reverse) layout(true);
    layout(false);
    if ((m == 6 || m == 8) && !b.reverse) layout(true);
}

void dedup_variants(Bench &b, hm_moe_dedup p, const vector<unsigned> &ids, Buffer<float> &y,
                    const vector<float> &want, size_t bytes) {
    size_t work = 42ull * p.m * p.k * p.hidden;
    y.poison();
    b.run("dedup_unsplit_nt", p.m, p.hidden, p.k, bytes, work,
          [&] { return hm::bench::dedup(b.ctx, p, hm::bench::Load::nt, false); },
          [&](Errors &e) { exact_bits(e, y.read(), want); });
    compare_loads(b, {"dedup_normal", "dedup_slc", "dedup_slc_dlc", "dedup_nt"},
                  p.m, p.hidden, p.k, bytes, work, y, want,
                  [&](auto mode) { return hm::bench::dedup(b.ctx, p, mode); });
    if (p.m < 2 || p.m > 8) return;
    vector<float> logits(p.m * p.experts, -100.f), bias = random_floats(p.experts);
    // The six raw scores sum to 64, so row zero's weights are exact in
    // binary. Bias ties all six at 14 and must not leak into the weights.
    constexpr unsigned raw[]{8, 9, 10, 11, 12, 14};
    for (unsigned i = 0; i < ids.size(); ++i) {
        logits[i / 6 * p.experts + ids[i]] = i < 6 ? float(raw[i] * raw[i]) : float(64 + i);
        if (i < 6) bias[ids[i]] = float(14 - raw[i]);
    }
    Buffer<float> dx(logits), db(bias), weights(ids.size());
    Buffer<unsigned> selected(ids.size());
    p.ids = selected.p;
    p.routes = weights.p;
    auto split = [&] {
        auto status = hm_moe_route_topk6_fp32(b.ctx, dx.p, db.p, selected.p, weights.p, nullptr,
                                               nullptr, nullptr, p.m, p.experts);
        return status == HM_OK ? hm_moe_decode_dedup(b.ctx, p) : status;
    };
    auto fused = [&](int round) {
        return hm_topk6_dedup_schedule(b.ctx, dx.p, db.p, selected.p, weights.p, p, round);
    };
    check(split());
    auto expected = y.read(), routes = weights.read();
    auto order = selected.read();
    if (b.error.read()[0] || !std::is_sorted(order.begin(), order.begin() + 6))
        fail("separate router failed tie control");
    vector<unsigned> oracle(order.size());
    vector<float> values(routes.size());
    for (unsigned r = 0; r < p.m; ++r)
        ref::route(logits.data() + r * p.experts, bias.data(), p.experts,
                   oracle.data() + 6 * r, values.data() + 6 * r);
    if (oracle != order) fail("route IDs disagree with stable CPU sort");
    if (std::memcmp(routes.data(), values.data(), 6 * sizeof(float)))
        fail("selection bias changed route weights");
    auto time = [&](const char *name, auto run) {
        y.poison();
        weights.poison();
        selected.poison();
        b.run(name, p.m, p.hidden, p.k, bytes + 4 * (logits.size() + bias.size()), work, run,
              [&](Errors &e) {
                  exact_bits(e, selected.read(), order);
                  exact_bits(e, weights.read(), routes);
                  exact_bits(e, y.read(), expected);
              });
    };
    if (!b.reverse) time("route_dedup_separate", split);
    time("route_dedup_fused", [&] { return fused(0); });
    if (b.reverse) time("route_dedup_separate", split);
    bool changed = false;
    for (auto &v : routes) {
        float value = ref::expand(ref::bf(v));
        changed |= value != v;
        v = value;
    }
    if (!changed) fail("route fixture missed BF16 rounding");
    Buffer<float> rounded(routes);
    auto ref_p = p;
    ref_p.routes = rounded.p;
    check(hm_moe_decode_dedup(b.ctx, ref_p));
    expected = y.read();
    time("route_dedup_fused_bf16", [&] { return fused(1); });
    logits.back() = NAN;
    Buffer<float> bad(logits);
    check(hm_topk6_dedup_schedule(b.ctx, bad.p, db.p, selected.p, weights.p, p, 0));
    device_error(b, HM_NONFINITE);
}

struct ZipDevice {
    Buffer<uint8_t> sm, escape;
    Buffer<unsigned> planes, prefix;
    explicit ZipDevice(const ref::Zip &z) : sm(z.sm), escape(z.escape), planes(z.planes), prefix(z.prefix) {}
    hm_zip3 get() const { return {sm.p, planes.p, prefix.p, escape.p, 120}; }
    size_t bytes() const { return sm.size + escape.size + 4 * (planes.size + prefix.size); }
};

// Synthetic BF16 data with both clustered and isolated HMZ3 escapes.
// Rates are approximate per 10,000 weights for the tested projection
// shapes. Identical bits feed both the raw and the encoded matrix.
vector<hm_bf16> projection_data(unsigned n, unsigned k) {
    vector<hm_bf16> values(size_t(n) * k);
    unsigned rate = k == 1280 ? (n == 8192 ? 319 : 326)
                              : n == 512 ? 271 : k == 3072 ? 238 : 236;
    for (size_t i = 0; i < values.size(); i += 8) {
        bool run = rng() % 20000 < rate;
        for (unsigned j = 0; j < 8; ++j) {
            unsigned bits = rng();
            bool escape = run || bits % 20000 < rate;
            unsigned exponent = escape ? (bits & 1 ? 119 : 127) : 120 + bits % 7;
            values[i + j] = ((bits >> 16) & 0x807f) | (exponent << 7);
        }
    }
    values.front() = 0x8000;
    values.back() = 1;
    return values;
}

void dense_variants(Bench &b, unsigned m, unsigned n, unsigned k) {
    auto w = projection_data(n, k);
    Buffer<hm_bf16> x(inputs(m * k)), dw(w), out(m * n);
    ZipDevice z{ref::Zip(w)};
    check(hm_bf16_gemm_bf16(b.ctx, x.p, dw.p, out.p, m, n, k));
    auto want = out.read();
    if (b.error.read()[0]) fail("raw dense control");
    size_t bytes = 2 * (x.size + out.size), work = 2ull * m * n * k;
    compare_loads(b, {"dense_rows_normal", "dense_rows_slc", "dense_rows_slc_dlc", "dense_rows_nt"},
                  m, n, k, bytes + 2 * dw.size, work, out, want, [&](auto policy) {
                      return hm::bench::dense(b.ctx, x.p, dw.p, out.p, m, n, k, policy);
                  });
    compare_loads<6>(b, {"zip3_rows_normal", "zip3_rows_slc", "zip3_rows_slc_dlc", "zip3_rows_nt",
                         "zip3_rows_sm_nt", "zip3_rows_meta_nt"},
                  m, n, k, bytes + z.bytes(), work, out, want, [&](auto policy) {
                      return hm::bench::dense(b.ctx, x.p, z.get(), out.p, m, n, k, policy);
                  });
}

void paired_bench(Bench &b, unsigned m, unsigned na, unsigned nb, unsigned k) {
    auto a = projection_data(na, k), w = projection_data(nb, k);
    Buffer<hm_bf16> x(inputs(m * k)), da(a), db(w), ya(m * na), yb(m * nb);
    ZipDevice za{ref::Zip(a)}, zb{ref::Zip(w)};
    auto split = [&](bool packed) {
        auto launch = [&](auto &raw, auto &z, auto &out, unsigned n) {
            return packed ? hm_zip3_gemm_bf16(b.ctx, x.p, z.get(), out.p, m, n, k)
                          : hm_bf16_gemm_bf16(b.ctx, x.p, raw.p, out.p, m, n, k);
        };
        auto status = launch(da, za, ya, na);
        return status == HM_OK ? launch(db, zb, yb, nb) : status;
    };
    check(split(false));
    auto left = ya.read(), right = yb.read();
    if (b.error.read()[0]) fail("paired dense control");
    for (bool packed : {false, true}) {
        for (bool pair : {b.reverse, !b.reverse}) {
            const char *name = packed ? (pair ? "zip3_pair" : "zip3_separate")
                                      : (pair ? "bf16_pair" : "bf16_separate");
            size_t weight = packed ? za.bytes() + zb.bytes() : 2 * (da.size + db.size);
            ya.poison();
            yb.poison();
            b.run(name, m, na + nb, k, weight + 2 * (x.size + ya.size + yb.size),
                  2ull * m * (na + nb) * k, [&] {
                      if (!pair) return split(packed);
                      if (packed)
                          return hm_zip3_gemm_pair_bf16(b.ctx, x.p, za.get(), zb.get(), ya.p, yb.p,
                                                        m, na, nb, k);
                      return hm_bf16_gemm_pair_bf16(b.ctx, x.p, da.p, db.p, ya.p, yb.p, m, na, nb, k);
                  }, [&](Errors &e) {
                      exact_bits(e, ya.read(), left);
                      exact_bits(e, yb.read(), right);
                  });
        }
    }
    if (k != 96) return;
    w.back() = 0x7f80;
    Buffer<hm_bf16> bad(w);
    ZipDevice invalid{ref::Zip(w)};
    check(hm_bf16_gemm_pair_bf16(b.ctx, x.p, da.p, bad.p, ya.p, yb.p, m, na, nb, k));
    device_error(b, HM_NONFINITE);
    check(hm_zip3_gemm_pair_bf16(b.ctx, x.p, za.get(), invalid.get(), ya.p, yb.p, m, na, nb, k));
    device_error(b, HM_NONFINITE);
}

void index_variants(Bench &b, hm_index p, Buffer<float> &scores, Buffer<float> &reference,
                    Buffer<unsigned> &lengths, Buffer<unsigned> &blocks, Buffer<int> &ids, size_t bytes) {
    auto want = reference.read();
    if (b.error.read()[0]) fail("index reference failed");
    auto check_scores = [&] {
        if (std::memcmp(scores.read().data(), want.data(), scores.size * sizeof(float)))
            fail("index score bits changed");
    };
    if (p.m > 1 && p.m < 16) {
        struct Case { const char *name; unsigned rows; bool hint; };
        std::array<Case, 5> cases{{
            {"index_per_row", 1, false}, {"index_4x64", 4, false}, {"index_4x64_w10", 4, true},
            {"index_8x64", 8, false}, {"index_8x64_w10", 8, true},
        }};
        if (b.reverse) std::reverse(cases.begin(), cases.end());
        for (auto c : cases) {
            scores.poison();
            b.run(c.name, p.m, p.n, 128, bytes, 0,
                  [&] { return hm::bench::index_rows(b.ctx, p, c.rows, c.hint); },
                  [&](Errors &) { check_scores(); });
        }
    }
    unsigned width = (p.n + 7) / 8;
    Buffer<unsigned> peaks(size_t(p.m) * width);
    Buffer<uint8_t> mask(peaks.size);
    size_t size = hm_select_scratch_bytes(p.m, p.n, 0);
    Buffer<unsigned> scratch(size / 4);
    hm_selection s{reference.p, lengths.p, nullptr, ids.p, mask.p, blocks.p, p.m, p.n, scratch.p, size};
    check(hm_select_tiled(b.ctx, s));
    auto token_ids = ids.read();
    auto block_ids = blocks.read();
    auto block_mask = mask.read();
    if (b.error.read()[0]) fail("selector reference failed");
    auto len = lengths.read();
    s.logits = scores.p;
    for (bool emit : {b.reverse, !b.reverse}) {
        auto score = [&] {
            return emit ? hm_index_iu8_with_maxima(b.ctx, p, peaks.p) : hm_index_iu8(b.ctx, p);
        };
        auto select = [&] {
            return emit ? hm_select_tiled_with_maxima(b.ctx, s, peaks.p) : hm_select_tiled(b.ctx, s);
        };
        scores.poison();
        b.run(emit ? "index_emit_maxima" : "index_logits", p.m, p.n, 128,
              bytes + (emit ? 4 * peaks.size : 0), 0, score, [&](Errors &) {
                  check_scores();
                  if (!emit) return;
                  auto got = peaks.read();
                  for (unsigned r = 0; r < p.m; ++r)
                      for (unsigned i = 0; i < width; ++i)
                          if (got[size_t(r) * width + i] !=
                              hm::block_key(want.data() + size_t(r) * p.n, i, len[r]))
                              fail("incorrect emitted block maximum");
              });
        auto check_ids = [&](Errors &e) {
            e.exact(ids.read(), token_ids);
            e.exact(blocks.read(), block_ids);
            e.exact(mask.read(), block_mask);
        };
        size_t output = 4 * (ids.size + blocks.size + lengths.size) + mask.size;
        auto time_selection = [&](const char *ranking, const char *both, auto run) {
            ids.poison(0x7f);
            blocks.poison(0x7f);
            mask.poison();
            b.run(ranking, p.m, p.n, HM_TOP_TOKENS,
                  4 * scores.size + output + (emit ? 4 * peaks.size : 0), 0, run, check_ids);
            b.run(both, p.m, p.n, HM_TOP_TOKENS, bytes + output, 0, [&] {
                auto status = score();
                return status == HM_OK ? run() : status;
            }, check_ids);
        };
        auto control = [&] {
            if (emit && p.n > HM_CANDIDATE_KEYS)
                time_selection("select_from_maxima_separate", "index_select_maxima_separate",
                               [&] { return hm::bench::separate_selection(b.ctx, s, peaks.p); });
        };
        if (b.reverse) control();
        time_selection(emit ? "select_from_maxima" : "select_from_logits",
                       emit ? "index_select_maxima" : "index_select_logits", select);
        if (!b.reverse) control();
    }
    if (p.n == 259) {
        Buffer<unsigned> bad_map(vector<unsigned>(p.m * p.pages.table_stride, UINT32_MAX));
        p.pages.table = bad_map.p;
        check(hm_index_iu8_with_maxima(b.ctx, p, peaks.p));
        device_error(b, HM_INVALID_ARGUMENT);
    }
}

void index_slot_checks(Bench &b, unsigned source) {
    constexpr unsigned capacity = 256;
    IndexSlots f(capacity, source);
    Buffer<uint8_t> pool(f.pool), q(f.q), mask(f.mask.size());
    Buffer<unsigned> table(f.table), lengths(f.lengths), peaks(f.peaks.size()), blocks(f.blocks.size());
    Buffer<float> weights(f.weights), scores(f.scores.size());
    Buffer<int> tokens(f.tokens.size());
    size_t bytes = hm_select_scratch_bytes(capacity, f.n, 0);
    Buffer<unsigned> scratch(bytes / 4);
    hm_kv_pages pages{pool.p, table.p, f.stride, f.pages, source};
    for (unsigned m = 1; m <= capacity; ++m) {
        if (source != HM_SOURCE_20 && m != 1 && m != 32 && m != 64 && m != capacity) continue;
        hm_index index{q.p, nullptr, weights.p, lengths.p, nullptr, scores.p, m, f.n, pages, nullptr};
        hm_selection selection{scores.p, lengths.p, nullptr, tokens.p, mask.p, blocks.p, m, f.n,
                               scratch.p, hm_select_scratch_bytes(m, f.n, 0)};
        scores.poison();
        peaks.poison(0x5a);
        blocks.poison(0x5a);
        tokens.poison(0x5a);
        mask.poison();
        // Both calls operate on all m independent rows. No row loop,
        // synchronization or page-table substitution between the launches.
        check(hm_index_iu8_with_maxima(b.ctx, index, peaks.p));
        check(hm_select_tiled_with_maxima(b.ctx, selection, peaks.p));
        if (b.error.read()[0]) fail("valid batched slot rejected");
        auto compare = [&](auto &device, const auto &want, const char *name) {
            auto got = device.read();
            size_t count = want.size() / capacity * m;
            if (std::memcmp(got.data(), want.data(), count * sizeof(got[0]))) {
                std::fprintf(stderr, "slot batch m=%u source=%u output=%s\n", m, source, name);
                fail("batched index or selection mismatch");
            }
        };
        compare(scores, f.scores, "scores");
        compare(peaks, f.peaks, "maxima");
        compare(tokens, f.tokens, "tokens");
        compare(mask, f.mask, "mask");
        compare(blocks, f.blocks, "blocks");
    }
}

void index_slot_checks(Bench &b) {
    for (unsigned src : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
        index_slot_checks(b, src);

    // Tie all keys across the resident grid or 65536 keys in each
    // streaming wave. The pinned final block must survive either split.
    constexpr unsigned m = 32, n = HM_CONTEXT_MAX, width = n / 8;
    Buffer<float> scores(size_t(m) * n);
    check(hipMemsetAsync(scores.p, 0, scores.size * sizeof(float)));
    vector<unsigned> maxima(size_t(m) * width, hm::score_key(0.f));
    for (unsigned r = 1; r <= m; ++r) maxima[r * width - 1] = UINT32_MAX;
    Buffer<unsigned> peaks(maxima), lengths(vector<unsigned>(m, n)), blocks(m * HM_TOP_BLOCKS);
    Buffer<int> tokens(m * HM_TOP_TOKENS);
    size_t bytes = hm_select_scratch_bytes(m, n, 0);
    Buffer<unsigned> scratch(bytes / 4);
    hm_selection selection{scores.p, lengths.p, nullptr, tokens.p, nullptr, blocks.p, m, n,
                           scratch.p, bytes};
    for (unsigned rows : {1u, 8u, m}) {
        selection.m = rows;
        selection.scratch_bytes = hm_select_scratch_bytes(rows, n, 0);
        tokens.poison();
        blocks.poison();
        scratch.poison(0x5a);
        check(hm_select_tiled_with_maxima(b.ctx, selection, peaks.p));
        auto ids = tokens.read();
        auto selected = blocks.read();
        if (b.error.read()[0]) fail("long batch selection rejected");
        for (unsigned i = 0; i < rows * HM_TOP_TOKENS; ++i)
            if (ids[i] != int(i % HM_TOP_TOKENS)) fail("long batch token tie");
        for (unsigned i = 0; i < rows * HM_TOP_BLOCKS; ++i) {
            unsigned j = i % HM_TOP_BLOCKS;
            if (selected[i] != (j + 1 == HM_TOP_BLOCKS ? width - 1 : j))
                fail("long batch block tie");
        }
    }
}

void selection_edges(Bench &b, unsigned n) {
    unsigned width = (n + 7) / 8;
    vector<float> host(n, -INFINITY);
    for (unsigned j = 0; j < HM_TOP_TOKENS; ++j) host[n - 1 - j] = j % 2 ? -0.f : 0.f;
    Buffer<unsigned> len(vector<unsigned>{n}), blocks(HM_TOP_BLOCKS);
    Buffer<int> ids(HM_TOP_TOKENS);
    size_t bytes = hm_select_scratch_bytes(1, n, 0);
    Buffer<unsigned> scratch(bytes / 4);
    for (float tail : {-INFINITY, 0.f, NAN, INFINITY}) {
        host[0] = tail;
        vector<unsigned> peaks(width);
        for (unsigned i = 0; i < width; ++i) peaks[i] = hm::block_key(host.data(), i, n);
        Buffer<float> scores(host);
        Buffer<unsigned> keys(peaks);
        hm_selection s{scores.p, len.p, nullptr, ids.p, nullptr, blocks.p, 1, n, scratch.p, bytes};
        for (bool emit : {false, true}) {
            check(emit ? hm_select_tiled_with_maxima(b.ctx, s, keys.p) : hm_select_tiled(b.ctx, s));
            if (std::isnan(tail) || tail == INFINITY) {
                device_error(b, HM_NONFINITE);
            } else if (ids.read() != ref::best(host, HM_TOP_TOKENS) || b.error.read()[0])
                fail("whole-bin boundary or partial tie");
        }
    }
}

// Time the two scale layouts over identical weight bytes and routes.
// Packed calls see only the shared FP8 entry in the raw descriptor table.
void time_expert_scales(Bench &b, hm_moe_grouped g, Buffer<float> &out, const vector<unsigned> &ids,
                        const vector<hm_expert> &raw, const vector<std::array<v6::Matrix, 3>> &matrices,
                        size_t weight_bytes) {
    const unsigned m = g.m, h = g.hidden, k = g.k, count = g.experts;
    constexpr unsigned lut = 0x79787776u;
    vector<bool> active(count);
    for (unsigned id : ids) active.at(id) = true;
    vector<unsigned> codes;
    vector<hm_expert_u2> descriptors(count);
    size_t saved = 0;
    for (unsigned id = 0; id < count; ++id) {
        if (!active[id]) continue;
        for (const auto &w : matrices[id]) {
            ref::Scales packed(w.scales, lut);
            if (packed.values.size() != 1) fail("unexpected HMU2 timing exception");
            codes.insert(codes.end(), packed.codes.begin(), packed.codes.end());
            saved += w.scales.size() - packed.codes.size() * sizeof(unsigned);
        }
    }
    Buffer<unsigned> words(codes), routes(ids);
    size_t cursor = 0;
    for (unsigned id = 0; id < count; ++id) {
        if (!active[id]) continue;
        auto view = [&](hm_weights w) {
            hm_scales2 s{words.p + cursor, lut, nullptr, nullptr, nullptr};
            cursor += size_t(h) * k / (32 * 16);
            return hm_weights_u2{w.data, s};
        };
        descriptors[id] = {view(raw[id].w1), view(raw[id].w3), view(raw[id].w2)};
    }
    if (cursor != words.size) fail("incomplete HMU2 timing table");
    Buffer<hm_expert_u2> table(descriptors);
    vector<hm_expert> shared(count + 1);
    shared.back() = raw.back();
    Buffer<hm_expert> only_shared(shared);
    auto compare = [&](const char *u8, const char *u2, auto args, auto control, auto packed,
                       size_t extra_bytes = 0) {
        out.poison();
        check(control(args));
        auto want = out.read();
        if (b.error.read()[0]) fail("raw MoE timing control rejected");
        auto encoded = args;
        encoded.expert = only_shared.p;
        for (bool compressed : {b.reverse, !b.reverse}) {
            out.poison();
            size_t bytes = weight_bytes + 6ull * m * k + 8 * ids.size() + extra_bytes;
            b.run(compressed ? u2 : u8, m, h, k, bytes - (compressed ? saved : 0), 42ull * m * h * k,
                  [&] { return compressed ? packed(encoded) : control(args); },
                  [&](Errors &e) { exact_bits(e, out.read(), want); });
        }
    };
    if (m <= 64) {
        Buffer<uint8_t> scratch(hm_moe_decode_dedup_scratch_bytes(m, k, h, count, 6));
        if (m <= 16) {
            hm_moe p{g.x, g.expert, routes.p, g.routes, scratch.p, out.p, m, k, h, count, 1u << 26};
            compare("persistent_moe_u8", "persistent_moe_u2", p,
                    [&](auto a) { return hm_moe_persistent_fast(b.ctx, a, 160); },
                    [&](auto a) { return hm_moe_persistent_fast_u2(b.ctx, {a, table.p}, 160); });
        }
        hm_moe_dedup d{g.x, g.expert, nullptr, nullptr, nullptr, routes.p, g.routes,
                       scratch.p, scratch.size, out.p, m, k, h, count, 6};
        compare("dedup_moe_u8", "dedup_moe_u2", d,
                [&](auto a) { return hm_moe_decode_dedup(b.ctx, a); },
                [&](auto a) { return hm_moe_decode_dedup_u2(b.ctx, {a, table.p}); });
    }
    if (m >= 64)
        compare("grouped_moe_u8", "grouped_moe_u2", g,
                [&](auto a) { return hm_moe_grouped_prefill(b.ctx, a); },
                [&](auto a) { return hm_moe_grouped_prefill_u2(b.ctx, {a, table.p}); },
                sizeof(unsigned) * (count + 1));
}

// Five hot experts and one rotating slot leave both empty and short spans.
// Mirror the raw descriptors without duplicating the native weight buffers.
void striped_parity(Bench &b, const v6::Moe &f, const vector<hm_expert> &raw,
                    const vector<hm_expert_u2> &packed) {
    constexpr unsigned experts = 384;
    vector<hm_expert> all(experts + 1), shared(experts + 1);
    vector<hm_expert_u2> routed(experts);
    for (unsigned e = 0; e < experts; ++e) {
        all[e] = raw[e % 6];
        routed[e] = packed[e % 6];
    }
    shared.back() = all.back() = raw.back();
    Buffer<hm_expert> weights(all), only_shared(shared);
    Buffer<hm_expert_u2> table(routed);
    for (unsigned m : {1920, 1970, 2048, 3890, 4096}) {
        vector<unsigned> ids(6 * m);
        vector<float> routes(6 * m);
        vector<hm_bf16> input(m * f.k);
        for (unsigned r = 0; r < m; ++r) {
            for (unsigned j = 0; j < 6; ++j) {
                unsigned slot = (j + r) % 6;
                ids[6 * r + j] = slot ? slot - 1 : 5 + r % 127;
                routes[6 * r + j] = f.routes[j];
            }
            for (unsigned c = 0; c < f.k; ++c) input[r * f.k + c] = f.x[(c + r) % f.k];
        }
        v9::Routes csr(ids, experts);
        Buffer<unsigned> offsets(csr.offsets), jobs(csr.jobs);
        Buffer<hm_bf16> x(input);
        Buffer<float> route(routes), out(input.size());
        Buffer<uint8_t> scratch(hm_moe_grouped_scratch_bytes(m, f.k, f.h, experts));
        hm_moe_grouped g{x.p, weights.p, offsets.p, jobs.p, route.p, scratch.p,
                         scratch.size, out.p, m, f.k, f.h, experts};
        check(hm_moe_grouped_prefill(b.ctx, g));
        auto want = out.read();
        if (b.error.read()[0]) fail("skewed control rejected");
        out.poison();
        scratch.poison();
        g.expert = only_shared.p;
        check(hm_moe_grouped_prefill_u2(b.ctx, {g, table.p}));
        Errors error;
        exact_bits(error, out.read(), want);
        if (b.error.read()[0]) fail("striped U2 rejected");
    }
}

// Keep the raw and HMU2 views on the very same packed weight bytes.
// Empty raw routed entries make an accidental use of base.expert visible.
void expert_u2_checks(Bench &b, unsigned m, unsigned k, unsigned h) {
    v6::Moe f(m, h, k);
    if (m == 12) {
        // Keep the high-exponent products finite while exercising both
        // subnormal scale codes and both upper endpoints in the directory.
        for (unsigned e = 0; e < 6; ++e)
            for (auto &w : f.w[e]) {
                constexpr uint8_t edge[] = {0, 1, 253, 254};
                std::copy_n(edge, 4, w.scales.begin());
                std::fill_n(w.data.begin() + 32, 32, 0);
            }
    }
    v9::Routes csr(f.ids, 6);
    Buffer<unsigned> ids(f.ids), offsets(csr.offsets), jobs(csr.jobs);
    Buffer<hm_bf16> x(f.x);
    Buffer<float> routes(f.routes), out(m * k);
    vector<hm_expert> raw(7), shared(7);
    std::array<std::optional<Buffer<uint8_t>>, 42> storage;
    unsigned at = 0;
    auto upload = [&](const v6::Matrix &w) {
        return hm_weights{storage[at++].emplace(w.data).p, storage[at++].emplace(w.scales).p};
    };
    for (unsigned i = 0; i < 7; ++i)
        raw[i] = {upload(f.w[i][0]), upload(f.w[i][1]), upload(f.w[i][2])};
    shared[6] = raw[6];
    Buffer<hm_expert> full(raw), only_shared(shared);
    size_t size = std::max(hm_moe_grouped_scratch_bytes(m, k, h, 6),
                           hm_moe_decode_dedup_scratch_bytes(m, k, h, 6, 6));
    Buffer<uint8_t> scratch(size);
    hm_moe p{x.p, full.p, ids.p, routes.p, scratch.p, out.p, m, k, h, 6, 1u << 26};
    hm_moe_dedup d{x.p, full.p, nullptr, nullptr, nullptr, ids.p, routes.p, scratch.p,
                   size, out.p, m, k, h, 6, 6};
    hm_moe_grouped g{x.p, full.p, offsets.p, jobs.p, routes.p, scratch.p,
                     size, out.p, m, k, h, 6};
    struct DeviceScales {
        std::optional<Buffer<unsigned>> codes, pages;
        std::optional<Buffer<hm_exceptions>> entries;
        std::optional<Buffer<uint8_t>> values;
    };
    for (unsigned lut : {0x79787776u, 0x797b7a76u}) {
        std::array<DeviceScales, 18> matrices;
        vector<hm_expert_u2> routed(6);
        for (unsigned i = 0; i < 6; ++i) {
            auto pack = [&](unsigned j, hm_weights w) {
                auto &dev = matrices[3 * i + j];
                ref::Scales host(f.w[i][j].scales, lut);
                hm_scales2 s{dev.codes.emplace(host.codes).p, lut, nullptr, nullptr, nullptr};
                if (host.values.size() > 1) {
                    s.pages = dev.pages.emplace(host.pages).p;
                    s.exceptions = dev.entries.emplace(host.index).p;
                    s.values = dev.values.emplace(host.values).p;
                }
                if (bool(s.pages) != (m == 12 || lut == 0x797b7a76u)) fail("wrong U2 exception fixture");
                return hm_weights_u2{w.data, s};
            };
            routed[i] = {pack(0, raw[i].w1), pack(1, raw[i].w3), pack(2, raw[i].w2)};
        }
        if (m == 1 && k == 5120) striped_parity(b, f, raw, routed);
        Buffer<hm_expert_u2> table(routed);
        auto parity = [&](const char *name, auto base, auto control, auto packed) {
            scratch.poison();
            out.poison();
            check(control(base));
            auto want = out.read();
            if (b.error.read()[0]) fail("raw expert control rejected");
            base.expert = only_shared.p;
            scratch.poison();
            out.poison();
            check(packed(base, table.p));
            Errors error;
            error.name = name;
            exact_bits(error, out.read(), want);
            if (b.error.read()[0]) fail("valid U2 expert rejected");
        };
        if (m <= 16)
            parity("persistent U2", p, [&](auto a) { return hm_moe_persistent_fast(b.ctx, a, 160); },
                   [&](auto a, auto t) { return hm_moe_persistent_fast_u2(b.ctx, {a, t}, 160); });
        parity("decode U2", d, [&](auto a) { return hm_moe_decode_dedup(b.ctx, a); },
               [&](auto a, auto t) { return hm_moe_decode_dedup_u2(b.ctx, {a, t}); });
        parity("grouped U2", g, [&](auto a) { return hm_moe_grouped_prefill(b.ctx, a); },
               [&](auto a, auto t) { return hm_moe_grouped_prefill_u2(b.ctx, {a, t}); });
        if (m == 3) {
            auto native = d;
            Buffer<hm_bf16> bf(vector<hm_bf16>(size_t(k) * h, ref::bf(0x1p-8f)));
            native.shared_w1_bf16 = native.shared_w3_bf16 = native.shared_w2_bf16 = bf.p;
            parity("BF16 shared U2", native, [&](auto a) { return hm_moe_decode_dedup(b.ctx, a); },
                   [&](auto a, auto t) { return hm_moe_decode_dedup_u2(b.ctx, {a, t}); });
            routed.back().w1.scales.codes = nullptr;
            Buffer<hm_expert_u2> invalid(routed);
            check(hm_moe_persistent_fast_u2(b.ctx, {p, invalid.p}, 160));
            device_error(b, HM_INVALID_ARGUMENT);
            check(hm_moe_decode_dedup_u2(b.ctx, {d, invalid.p}));
            device_error(b, HM_INVALID_ARGUMENT);
            check(hm_moe_grouped_prefill_u2(b.ctx, {g, invalid.p}));
            device_error(b, HM_INVALID_ARGUMENT);
        }
        if (m == 1 || m == 3 || m == 9) {
            auto incomplete = shared;
            incomplete.back().w2 = {};
            Buffer<hm_expert> missing_shared(incomplete);
            auto bad = p;
            bad.expert = missing_shared.p;
            check(hm_moe_persistent_fast_u2(b.ctx, {bad, table.p}, 160));
            device_error(b, HM_INVALID_ARGUMENT);
        }
    }
}

void grouped_checks(Bench &b) {
    for (unsigned m : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65}) grouped_errors(b, m);
    grouped_errors(b, v9::tail_rows);
    for (unsigned m : {1, 3, 6, 9, 12, 16, 17, 32, 33, 64})
        expert_u2_checks(b, m, m == 3 ? 256 : 96, m == 3 ? 160 : 64);
    expert_u2_checks(b, 1, 2080, 64);
    expert_u2_checks(b, 1, 5120, 32);
}

void primitive_checks(Bench &b) {
    check_fp4_strips<<<256, 256>>>(b.error.p);
    check(hipGetLastError());
    if (b.error.read()[0]) fail("packed MXFP4 strip mismatch");
    check_wave32<<<1, 256>>>(b.error.p);
    check(hipGetLastError());
    if (b.error.read()[0]) fail("wave32 reduction or scan mismatch");
}

// Exercise all new dispatch paths before doing a complete timed run.
// Reuse the same device comparisons and FP32 references as the full gate.
void v16b_checks(Bench &b) {
    primitive_checks(b);
    index_slot_checks(b);
    selection_edges(b, 131073);
    tiled_index_bench(b, 5, 131073, true, true);
    tiled_index_bench(b, 16, 65539, true, true);
    tiled_index_bench(b, 32, 32771, true, true);
    attention_parity(b, 17);
    for (unsigned n : {3072, 4096}) attention_parity(b, 2048, n);
    for (unsigned m : {1, 32, 33}) hc_bench(b, m, 5120);
    for (unsigned width : {2056, 6144}) hc_bench(b, 3, width);
    prefill_bench(b, 129, 131, 2064);
    prefill_bench(b, 1024, 1280, 2048);
    zip_bench(b, 65, 67, 2080, true);
    zip_bench(b, 1024, 1280, 2048, true);
    for (unsigned m : {8, 24, 64}) strided_fp8_bench(b, m, 3, 1024, 4096, m == 8);
    packed_fp8_bench(b, 64, 3, 1024, 4096);
    for (unsigned m : {1, 6, 12, 16, 17, 32, 33, 48, 1920, 3890, 4096})
        packed_fp8_bench(b, m, 2, 35, 512);
    for (unsigned m : {17, 24, 32}) {
        prefill_bench(b, m, 131, 2064);
        zip_bench(b, m, 67, 2080, true);
    }
    for (unsigned m : {1, 6, 9}) dedup_bench(b, m, 6, true);
}

void bench_v16(Bench &b, const v9::RouteTrace *trace) {
    primitive_checks(b);
    for (unsigned m = 1; m <= 16; ++m) {
        dense_variants(b, m, 1280, 5120);
        dense_variants(b, m, 5120, 3072);
        paired_bench(b, m, 1280, 512, 5120);
        strided_fp8_bench(b, m, 3, 1024, 4096, true);
        dedup_bench(b, m, 0, true);
    }
    for (unsigned m : {1, 6, 16}) {
        dense_variants(b, m, 512, 5120);
        dense_variants(b, m, 5120, 2048);
        dense_variants(b, m, 8192, 1280);
        dense_variants(b, m, 12288, 1280);
        dense_variants(b, m, 35, 96);
        paired_bench(b, m, 3, 35, 96);
    }
    strided_fp8_bench(b, 6, 2, 35, 96, true);
    selection_edges(b, 4097);
    selection_edges(b, 131073);
    index_slot_checks(b);
    for (unsigned m = 2; m <= 15; ++m) tiled_index_bench(b, m, 259, true, true);
    for (unsigned m : {2, 5, 8, 15}) {
        compact_index_bench(b, m, 32771);
        tiled_index_bench(b, m, 65536, false, true);
    }
    tiled_index_bench(b, 64, 69650, false, true);
    tiled_index_bench(b, 5, 131073, false, true);
    tiled_index_bench(b, 1, HM_CONTEXT_MAX, false, true);
    for (unsigned m : {1, 6, 8, 9, 64, 65, 512, 2048}) hc_bench(b, m, 5120);
    for (unsigned width : {8, 2056, 6144}) hc_bench(b, 3, width);
    grouped_checks(b);
    if (trace)
        grouped_bench(b, {trace->rows}, GroupBench::panels, trace);
    else
        grouped_bench(b, {64, 128, 512, 2048, 4096}, GroupBench::panels);
    for (unsigned m : {32, 33}) hc_bench(b, m, 5120);
}
