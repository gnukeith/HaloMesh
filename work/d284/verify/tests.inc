// Regression (y16): the unordered pass-1 merge sequence is a positional input to the sampled
// draft consumer, so the whole sequence and every score bit are pinned, not just the winner
// set. Expected sequences are rebuilt from the documented contract (best score first, ties by
// lower id, -0.0f and +0.0f in one tie class, grouped by coarse score bucket, input order
// inside a group, sentinel tail) and never from the merge itself.
static void test_dspine2_merge_unordered_sequence() {
    struct Shape { uint32_t k_per_rank, k_out, rows; };
    struct Ent { float v; uint32_t id, bucket; };
    // Shapes straddle the merge width guards: k_out 64/65, k_out == 3 * k_per_rank, the 1024
    // cap on both widths, the n <= 64 selection branch and rows == 0.
    const Shape shapes[] = {{kDspine2Pass1TopK, kDspine2Pass1TopK, 6}, {22, 64, 2},
                            {22, 65, 2}, {22, 66, 2}, {1025, kDspine2Pass1TopK, 1},
                            {kDspine2Pass1TopK, 1025, 1}, {21, 40, 1},
                            {kDspine2Pass1TopK, kDspine2Pass1TopK, 0}};
    Engine e;
    SeqState sq;
    sq.seq_id = 7;
    sq.emitted = 3;
    sq.sp.temperature = 0.8f;
    sq.sp.top_p = 1.f;
    sq.sp.top_k = 0;
    sq.sp.seed = 12345;
    for (const Shape &s : shapes) {
        const size_t stride = size_t(s.rows) * s.k_per_rank;
        const uint32_t n_in = 3 * s.k_per_rank;
        std::vector<uint32_t> rids(3 * stride, UINT32_MAX);
        std::vector<float> rvals(3 * stride, -INFINITY);
        Rng rng(0x6d65726765ULL ^ (uint64_t(s.k_per_rank) << 20) ^ s.k_out);
        for (uint32_t r = 0; r < s.rows; ++r) {
            std::vector<std::pair<uint32_t, float>> in(n_in);
            for (uint32_t j = 0; j < n_in; ++j) {
                in[j].first = uint32_t(rng.next() % 120000u);
                in[j].second = float(rng.next() % 20001u) * 0.001f - 10.f;
            }
            const uint32_t kind = r % 6;
            if (kind == 0) {
                // Disjoint per-rank shards inside the vocabulary.
                for (uint32_t j = 0; j < n_in; ++j)
                    in[j].first = (j / s.k_per_rank) * 43104u + j % s.k_per_rank;
            } else if (kind == 1) {
                // One id twice with +0.0f and -0.0f must stay a single tie class across the cut.
                const uint32_t head = n_in / 8; // Even, so the cutoff falls inside a pair.
                std::vector<std::pair<uint32_t, float>> z;
                for (uint32_t v = 0; 2 * v + 1 < n_in - head; ++v) {
                    z.push_back({v, 0.0f});
                    z.push_back({v, -0.0f});
                }
                for (size_t i = z.size(); i > 1; --i)
                    std::swap(z[i - 1], z[size_t(rng.next() % i)]);
                for (uint32_t j = 0; j < n_in; ++j)
                    in[j] = j < head ? std::make_pair(60000u + j, 1.0f)
                                     : (size_t(j - head) < z.size() ? z[j - head]
                                                                    : std::make_pair(70000u, -1.0f));
            } else if (kind == 2) {
                for (uint32_t j = 0; j < n_in; j += 7) in[j].second = (j % 14) ? NAN : INFINITY;
                for (uint32_t j = 3; j < n_in; j += 11) in[j].first = UINT32_MAX;
                for (uint32_t j = 5; j < n_in; j += 13) in[j].second = -INFINITY;
            } else if (kind == 3) {
                for (uint32_t j = 0; j < n_in; ++j) {
                    in[j].first = UINT32_MAX;
                    in[j].second = -INFINITY;
                }
            } else if (kind == 4) {
                in[n_in / 2].first = 0x80000001u; // High id, not the sentinel: generic fallback.
            } else {
                for (uint32_t j = 0; j < n_in; ++j) in[j].second = float(j % 4) * 0.5f;
            }
            for (uint32_t j = 0; j < n_in; ++j) {
                const size_t o = size_t(j / s.k_per_rank) * stride + size_t(r) * s.k_per_rank +
                                 j % s.k_per_rank;
                rids[o] = in[j].first;
                rvals[o] = in[j].second;
            }
        }
        std::vector<uint32_t> oids(size_t(s.rows) * s.k_out, 0);
        std::vector<float> ovals(size_t(s.rows) * s.k_out, 0.f);
        dspine2_merge_topk(rids.data(), rvals.data(), s.rows, s.k_per_rank, s.k_out, oids.data(),
                           ovals.data(), false);
        for (uint32_t r = 0; r < s.rows; ++r) {
            std::vector<Ent> v;
            bool high = false;
            for (unsigned rank = 0; rank < 3; ++rank) {
                for (uint32_t i = 0; i < s.k_per_rank; ++i) {
                    const size_t o = size_t(rank) * stride + size_t(r) * s.k_per_rank + i;
                    uint32_t raw = 0;
                    std::memcpy(&raw, &rvals[o], sizeof(raw));
                    const uint32_t id = rids[o];
                    if (id == UINT32_MAX || (raw & 0x7f800000u) == 0x7f800000u) continue;
                    if (id >= 0x80000000u) high = true;
                    const uint32_t cmp = raw == 0x80000000u ? 0u : raw;
                    v.push_back({rvals[o], id,
                                 (cmp & 0x80000000u) ? (cmp >> 21) : ((cmp >> 21) ^ 0x3ffu)});
                }
            }
            const size_t n = v.size();
            const size_t keep = std::min<size_t>(s.k_out, n);
            // The order is only defined when every valid entry is kept or above the nth_element
            // width; the high-id fallback and the narrow branch leave it unspecified.
            const bool exact = !high && (keep == n || n > 64);
            std::vector<uint32_t> ord(n);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t x, uint32_t y) {
                return v[x].v != v[y].v ? v[x].v > v[y].v : v[x].id < v[y].id;
            });
            std::vector<uint32_t> eids(s.k_out, UINT32_MAX);
            std::vector<float> evals(s.k_out, -INFINITY);
            size_t w = 0;
            if (exact && keep == n) {
                for (size_t i = 0; i < n; ++i) {
                    eids[i] = v[i].id;
                    evals[i] = v[i].v;
                }
                w = n;
            } else if (exact) {
                const Ent &t = v[ord[keep - 1]];
                size_t m = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (v[i].bucket < t.bucket) {
                        eids[w] = v[i].id;
                        evals[w] = v[i].v;
                        ++w;
                    } else if (v[i].bucket == t.bucket) {
                        ++m;
                    }
                }
                if (keep - w == m) {
                    // The whole boundary bucket is kept, so it stays in input order.
                    for (size_t i = 0; i < n; ++i)
                        if (v[i].bucket == t.bucket) {
                            eids[w] = v[i].id;
                            evals[w] = v[i].v;
                            ++w;
                        }
                } else {
                    for (size_t i = 0; i < n; ++i)
                        if (v[i].bucket == t.bucket &&
                            (v[i].v != t.v ? v[i].v > t.v : v[i].id < t.id)) {
                            eids[w] = v[i].id;
                            evals[w] = v[i].v;
                            ++w;
                        }
                    for (size_t i = 0; i < n && w < keep; ++i)
                        if (v[i].bucket == t.bucket && v[i].v == t.v && v[i].id == t.id) {
                            eids[w] = v[i].id;
                            evals[w] = v[i].v;
                            ++w;
                        }
                }
            } else {
                for (size_t i = 0; i < keep; ++i) {
                    eids[i] = v[ord[i]].id;
                    evals[i] = v[ord[i]].v;
                }
                w = keep;
            }
            CHECK(w == keep);
            const uint32_t *gi = oids.data() + size_t(r) * s.k_out;
            const float *gv = ovals.data() + size_t(r) * s.k_out;
            if (exact) {
                for (uint32_t i = 0; i < s.k_out; ++i) {
                    uint32_t gb = 0, eb = 0;
                    std::memcpy(&gb, &gv[i], sizeof(gb));
                    std::memcpy(&eb, &evals[i], sizeof(eb));
                    CHECK(gi[i] == eids[i] && gb == eb);
                }
                if (s.k_out <= kDspine2Pass1TopK && eids[0] != UINT32_MAX) {
                    // Real consumers must see the same proposal from the merged row and from the
                    // contract sequence; the sampled sparse row is positional.
                    uint32_t tg = 0, te = 0, gg = 0, ge = 0;
                    double pg = 0.0, pe = 0.0;
                    SeqState::SparseQRow sg{}, se{};
                    CHECK(dspine2_select_token(e, sq, gi, gv, s.k_out, false, 42, 1, &sg, &tg,
                                               &pg) == HM_ENGINE_OK);
                    CHECK(dspine2_select_token(e, sq, eids.data(), evals.data(), s.k_out, false,
                                               42, 1, &se, &te, &pe) == HM_ENGINE_OK);
                    CHECK(tg == te && pg == pe && sg.count == se.count);
                    for (uint32_t i = 0; i < sg.count; ++i)
                        CHECK(sg.ids[i] == se.ids[i] && sg.probs[i] == se.probs[i]);
                    CHECK(dspine2_select_token(e, sq, gi, gv, s.k_out, true, 42, 1, nullptr,
                                               &gg) == HM_ENGINE_OK);
                    CHECK(dspine2_select_token(e, sq, eids.data(), evals.data(), s.k_out, true,
                                               42, 1, nullptr, &ge) == HM_ENGINE_OK);
                    CHECK(gg == ge);
                }
            } else {
                // Unspecified order: the (id, score bit) multiset must still match.
                using Key = std::pair<float, std::pair<uint32_t, uint32_t>>;
                auto key = [](uint32_t id, float val) {
                    uint32_t raw = 0;
                    std::memcpy(&raw, &val, sizeof(raw));
                    return Key{val, {id, raw}};
                };
                auto cmp = [](const Key &x, const Key &y) {
                    if (x.first != y.first) return x.first > y.first;
                    if (x.second.first != y.second.first) return x.second.first < y.second.first;
                    return x.second.second > y.second.second;
                };
                std::vector<Key> got, want;
                for (uint32_t i = 0; i < s.k_out; ++i) {
                    got.push_back(key(gi[i], gv[i]));
                    want.push_back(key(eids[i], evals[i]));
                }
                std::sort(got.begin(), got.end(), cmp);
                std::sort(want.begin(), want.end(), cmp);
                CHECK(got == want);
            }
        }
    }
}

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

