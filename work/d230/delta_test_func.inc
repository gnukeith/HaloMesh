// D230 zero-fuzz regression: y20 fast unordered merge skips depths >= max_count exactly.
static void test_dspine2_y20_skip_depth() {
    constexpr uint32_t k = kDspine2Pass1TopK, L = kDspine2Block;
    const uint32_t poison = 0xDEADBEEFu;
    struct Shape { uint32_t bs, md; uint8_t counts[kDspine2Slots]; };
    const Shape shapes[] = {
        {1, 1, {1}}, {1, 8, {8}}, {2, 4, {4, 2}}, {2, 8, {1, 8}},
        {4, 2, {2, 1, 2, 1}}, {4, 8, {8, 1, 3, 5}},
        {8, 3, {3, 1, 2, 1, 3, 2, 1, 2}}, {8, 8, {8, 1, 2, 3, 4, 5, 6, 7}},
    };
    auto fill = [&](const Shape &sh, uint32_t pat, std::vector<uint32_t> &rids,
                    std::vector<float> &rvals) {
        const size_t rows = size_t(sh.bs) * L, n = rows * k;
        rids.resize(3 * n); rvals.resize(3 * n);
        for (unsigned rk = 0; rk < 3u; ++rk)
            for (uint32_t b = 0; b < sh.bs; ++b)
                for (uint32_t j = 0; j < L; ++j) {
                    const size_t row = size_t(b) * L + j;
                    for (uint32_t i = 0; i < k; ++i) {
                        uint32_t id = uint32_t((rk * 43104u + b * 7919u + j * 104729u + i * 3u) %
                                               120000u);
                        float v = float(int((i * 2654435761u + j * 97u + b * 13u) >> 8) %
                                            20001) * 0.001f - 10.f;
                        if (pat == 1) {
                            v = float((i + j + b) % 5u) * 0.25f;
                            if ((i + j) % 17u == 0u) v = (i & 1u) ? -0.0f : 0.0f;
                        }
                        if (pat >= 2) {
                            if (j >= sh.md) {
                                const uint32_t mo = i % 11u;
                                if (mo == 0u) { id = UINT32_MAX; v = -INFINITY; }
                                else if (mo == 1u) id = 0x80000001u;
                                else if (mo == 2u) { id = UINT32_MAX - 1u; v = NAN; }
                                else if (mo == 3u) v = INFINITY;
                                else if (mo == 4u) { uint32_t sub = 1u; std::memcpy(&v, &sub, 4); }
                                else if (mo == 5u) v = -0.0f;
                                else if (mo == 6u) v = 0.0f;
                            } else if (pat == 2) {
                                if (i % 131u == 7u) { id = UINT32_MAX; v = -INFINITY; }
                                if (i % 197u == 19u) v = NAN;
                                if (i % 211u == 31u) v = -0.0f;
                            } else {
                                if (i == 99u + (b % 7u)) id = 0x80000001u;
                                if (i == 173u + (j % 5u)) { uint32_t sub = 1u; std::memcpy(&v, &sub, 4); }
                                if (i == 277u) v = NAN;
                                if (i == 383u) { id = UINT32_MAX; v = -INFINITY; }
                            }
                        }
                        rids[size_t(rk) * n + row * k + i] = id;
                        rvals[size_t(rk) * n + row * k + i] = v;
                    }
                }
    };
    for (const Shape &sh : shapes) {
        const uint32_t rows = sh.bs * L;
        std::vector<uint32_t> rids;
        std::vector<float> rvals;
        std::vector<uint32_t> f_ids(size_t(rows) * k);
        std::vector<float> f_vals(size_t(rows) * k);
        std::vector<uint32_t> o_ids; std::vector<float> o_vals;
        auto init = [&]() {
            o_ids.assign(size_t(rows) * k, poison);
            o_vals.assign(size_t(rows) * k, 0.f);
            for (float &v : o_vals) std::memcpy(&v, &poison, 4);
        };
        auto live_eq = [&](uint32_t d, bool flip_ref) {
            for (uint32_t r = 0; r < rows; ++r) {
                if (r % L >= d) continue;
                const size_t o = size_t(r) * k;
                const uint32_t *ri = flip_ref ? o_ids.data() : f_ids.data();
                const float *rv = flip_ref ? o_vals.data() : f_vals.data();
                const uint32_t *gi = flip_ref ? f_ids.data() : o_ids.data();
                const float *gv = flip_ref ? f_vals.data() : o_vals.data();
                CHECK(std::memcmp(ri + o, gi + o, k * 4) == 0);
                CHECK(std::memcmp(rv + o, gv + o, k * 4) == 0);
            }
        };
        for (uint32_t pat = 0; pat < 4u; ++pat) {
            fill(sh, pat, rids, rvals);
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, f_ids.data(), f_vals.data(),
                               false, L);
            init();
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(), o_vals.data(),
                               false, sh.md);
            live_eq(sh.md, false);
            for (uint32_t r = 0; r < rows; ++r) if (r % L >= sh.md) {
                const size_t o = size_t(r) * k;
                for (uint32_t i = 0; i < k; ++i) {
                    uint32_t vb = 0; std::memcpy(&vb, &o_vals[o + i], 4);
                    CHECK(o_ids[o + i] == poison && vb == poison);
                }
            }
            init();
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(), o_vals.data(),
                               false, 1000u);
            live_eq(L, false);
            CHECK(std::memcmp(f_ids.data(), o_ids.data(), f_ids.size() * 4) == 0);
            CHECK(std::memcmp(f_vals.data(), o_vals.data(), f_vals.size() * 4) == 0);
            const uint32_t tr[] = {L, 1u, 5u, 3u, 2u, L, sh.md};
                for (uint32_t d : tr) {
                const std::vector<uint32_t> pi = o_ids;
                const std::vector<float> pv = o_vals;
                dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(),
                                   o_vals.data(), false, d);
                live_eq(d, false);
                for (uint32_t r = 0; r < rows; ++r) if (r % L >= d) {
                    const size_t o = size_t(r) * k;
                    CHECK(std::memcmp(pi.data() + o, o_ids.data() + o, k * 4) == 0);
                    CHECK(std::memcmp(pv.data() + o, o_vals.data() + o, k * 4) == 0);
                }
            }
        }
        // Real consumers on exact + sentinel/fallback patterns.
        for (uint32_t pat : {0u, 2u, 3u}) {
            fill(sh, pat, rids, rvals);
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, f_ids.data(), f_vals.data(),
                               false, L);
            init();
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(), o_vals.data(),
                               false, sh.md);
            Engine e;
            e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
            std::vector<SeqState> seqs(sh.bs);
            e.slot_seq.assign(sh.bs, nullptr);
            Dspine2Batch batch{};
            for (uint32_t b = 0; b < sh.bs; ++b) {
                seqs[b].seq_id = 500u + b; seqs[b].slot = int(b); seqs[b].emitted = 2;
                seqs[b].sp = {0.8f, 1.f, 0u, 4242u, 0u, 0u, 0u};
                e.slot_seq[b] = &seqs[b];
                CHECK(batch.add({0u, sh.counts[b], 55u, b, 16u}, nullptr, nullptr));
            }
            uint8_t kf[kDspine2Slots]{}, kp[kDspine2Slots]{};
            auto sf = dspine2_pass1_prefix_lengths(e, batch, f_ids.data(), f_vals.data(), k, 0.05, kf);
            auto sp = dspine2_pass1_prefix_lengths(e, batch, o_ids.data(), o_vals.data(), k, 0.05, kp);
            CHECK(sf == sp);
            uint32_t eff = 0;
            if (sf == HM_ENGINE_OK) {
                CHECK(std::memcmp(kf, kp, sizeof(kf)) == 0);
                for (uint32_t b = 0; b < sh.bs; ++b) eff = std::max<uint32_t>(eff, kp[b]);
            } else {
                for (uint32_t b = 0; b < sh.bs; ++b) { kp[b] = sh.counts[b]; eff = std::max<uint32_t>(eff, kp[b]); }
            }
            CHECK(eff <= sh.md);
            std::vector<uint32_t> tok0(sh.bs, UINT32_MAX);
            for (uint32_t b = 0; b < sh.bs; ++b) {
                const size_t off = size_t(b) * L * k;
                SeqState::SparseQRow qf{}, qp{};
                uint32_t tf = 0, tp = 0; double pf = 0, pp = 0;
                auto af = dspine2_select_token(e, seqs[b], f_ids.data() + off, f_vals.data() + off,
                                               k, false, 7u, 0u, &qf, &tf, &pf);
                auto ap = dspine2_select_token(e, seqs[b], o_ids.data() + off, o_vals.data() + off,
                                               k, false, 7u, 0u, &qp, &tp, &pp);
                CHECK(af == ap);
                if (af == HM_ENGINE_OK) {
                    CHECK(tf == tp && std::memcmp(&pf, &pp, 8) == 0 && qf.count == qp.count);
                    CHECK(std::memcmp(qf.ids, qp.ids, qp.count * 4) == 0);
                    CHECK(std::memcmp(qf.probs, qp.probs, qp.count * 8) == 0);
                    tok0[b] = tp;
                }
                uint32_t gf = 0, gp = 0;
                auto bgf = dspine2_select_token(e, seqs[b], f_ids.data() + off, f_vals.data() + off,
                                                k, true, 7u, 0u, nullptr, &gf);
                auto bgp = dspine2_select_token(e, seqs[b], o_ids.data() + off, o_vals.data() + off,
                                                k, true, 7u, 0u, nullptr, &gp);
                CHECK(bgf == bgp && gf == gp);
            }
            // Tail bulk pack j=1..eff-1 for every slot, compact scan only j<target_k[b].
            const size_t tail_n = size_t(eff ? eff - 1u : 0u) * sh.bs * k;
            std::vector<uint32_t> step_ids(tail_n), fstep(tail_n);
            uint32_t ctot = 0, ftot = 0;
            for (uint32_t j = 1; j < eff; ++j) for (uint32_t b = 0; b < sh.bs; ++b) {
                const size_t src = (size_t(b) * L + j) * k;
                const size_t dst = (size_t(j - 1u) * sh.bs + b) * k;
                std::memcpy(step_ids.data() + dst, o_ids.data() + src, k * 4);
                std::memcpy(fstep.data() + dst, f_ids.data() + src, k * 4);
                CHECK(std::memcmp(step_ids.data() + dst, fstep.data() + dst, k * 4) == 0);
                if (sf == HM_ENGINE_OK && j < kp[b])
                    for (uint32_t c = 0; c < k; ++c) {
                        ctot += step_ids[dst + c] < uint32_t(kVocab);
                        ftot += fstep[dst + c] < uint32_t(kVocab);
                    }
            }
            CHECK(ctot == ftot);
            // Ordered spine default depth covers all rows; explicit depth skips whole dead blocks.
            {
                const uint32_t sr = sh.bs * 7u, tk = 16u;
                const size_t sn = size_t(sr) * tk;
                std::vector<uint32_t> si(3 * sn);
                std::vector<float> sv(3 * sn);
                for (size_t q = 0; q < 3 * sn; ++q) {
                    si[q] = uint32_t((q * 37u + 11u) % 50000u);
                    sv[q] = float(int(q % 97u) - 48) * 0.125f;
                }
                std::vector<uint32_t> ro(sn), oo(sn, poison);
                std::vector<float> rv(sn), ov(sn);
                for (float &x : ov) std::memcpy(&x, &poison, 4);
                dspine2_merge_topk(si.data(), sv.data(), sr, tk, tk, ro.data(), rv.data(), true, L);
                dspine2_merge_topk(si.data(), sv.data(), sr, tk, tk, oo.data(), ov.data(), true, L);
                CHECK(std::memcmp(ro.data(), oo.data(), sn * 4) == 0);
                CHECK(std::memcmp(rv.data(), ov.data(), sn * 4) == 0);
                std::fill(oo.begin(), oo.end(), poison);
                for (float &x : ov) std::memcpy(&x, &poison, 4);
                dspine2_merge_topk(si.data(), sv.data(), sr, tk, tk, oo.data(), ov.data(), true, 3);
                for (uint32_t r = 0; r < sr; ++r) {
                    const size_t o = size_t(r) * tk;
                    if (r % L < 3u) {
                        CHECK(std::memcmp(ro.data() + o, oo.data() + o, tk * 4) == 0);
                        CHECK(std::memcmp(rv.data() + o, ov.data() + o, tk * 4) == 0);
                    } else {
                        for (uint32_t x = 0; x < tk; ++x) {
                            uint32_t vb = 0; std::memcpy(&vb, &ov[o + x], 4);
                            CHECK(oo[o + x] == poison && vb == poison);
                        }
                    }
                }
            }
        }
    }
    // Live error mutation: an all-sentinel live row becomes sentinel and select errors.
    {
        std::vector<uint32_t> rids, fids(size_t(8 * k));
        std::vector<float> rvals, fvals(size_t(8 * k));
        rids.assign(3 * 8 * k, 1u);
        rvals.assign(3 * 8 * k, 0.5f);
        for (size_t rk = 0; rk < 3; ++rk) {
            std::fill(rids.begin() + rk * 8 * k, rids.begin() + (rk + 1) * 8 * k, UINT32_MAX);
            std::fill(rvals.begin() + rk * 8 * k, rvals.begin() + (rk + 1) * 8 * k, -INFINITY);
        }
        dspine2_merge_topk(rids.data(), rvals.data(), 8, k, k, fids.data(), fvals.data(), false, 4);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(fids[i] == UINT32_MAX);
            uint32_t vb = 0; std::memcpy(&vb, &fvals[i], 4);
            CHECK(vb == 0xff800000u);
        }
        Engine e; SeqState s; s.seq_id = 3; s.emitted = 1; s.sp = {0.8f, 1.f, 0u, 9u, 0u, 0u, 0u};
        uint32_t tok = 0;
        CHECK(dspine2_select_token(e, s, fids.data(), fvals.data(), k, true, 1u, 0u, nullptr, &tok) ==
              HM_ENGINE_E_HIP);
    }
}
