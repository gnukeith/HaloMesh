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
